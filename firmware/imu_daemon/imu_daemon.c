/*
 * imu_daemon.c - Board-native LSM6DSV IMU daemon.
 *
 * Owns one LSM6DSV over /dev/i2c-N (the vendor application must not be
 * configured to use the same chip), configures accelerometer and gyroscope
 * at the same ODR, batches both plus the chip timestamp into the hardware
 * FIFO, drains the FIFO on a fixed polling cadence and serves one frame per
 * sample over TCP. Nothing is ever repeated or interpolated: a sample with a
 * missing half is flagged, not filled.
 *
 * Why this exists: the vendor stream refreshes the accelerometer only every
 * 6-20 gyro samples and repeats it in between.
 *
 * What the daemon does NOT do, on purpose: unit conversion and clock fitting.
 * Every frame carries the raw int16 LSBs, the raw 32-bit chip timestamp, the
 * CLOCK_MONOTONIC time of the FIFO read that delivered it and its position in
 * that read. The host maps chip ticks to board time offline from the whole
 * record, which is reproducible and cannot hide latency. `timestamp_us` is a
 * provisional board-time estimate for live consumers only.
 *
 * Wire format (same framing as enc_daemon so FrameDecoder is shared):
 *   8-byte prefix: magic uint32 LE (0x33494d55) + payload_size uint32 LE
 *   payload: msgpack fixmap keyed by unsigned ints, minimal-width uints.
 *   message_type 9 (sample):
 *     1=stream_id 2=message_type 3=sequence 4=timestamp_us(provisional)
 *     100=chip_ticks 101=read_us 102=word_index 103=words_in_read
 *     104..109=gx gy gz ax ay az as uint16 two's complement
 *     110=temp_raw uint16 two's complement (last FIFO temperature word)
 *     111=flags 112=tag_cnt
 *   message_type 10 (info, once per second):
 *     1=stream_id 2=message_type 3=sequence 4=timestamp_us
 *     100=who_am_i 101=ctrl1 102=ctrl2 103=ctrl3 104=ctrl6 105=ctrl7
 *     106=ctrl8 107=ctrl9 108=fifo_ctrl3 109=fifo_ctrl4 110=freq_fine
 *     111=overrun_count 112=i2c_error_count 113=fifo_max_words
 *     114=parity_error_count
 *   flags: bit0 FIFO overrun latched since last frame, bit1 gyro word missing,
 *          bit2 accel word missing, bit3 timestamp word missing (chip_ticks
 *          extrapolated from the previous sample), bit4 I2C error in this read.
 *
 * Register map and codes from ST lsm6dsv_reg.h (verified 2026-10-15).
 */

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <linux/i2c.h>
#include <linux/i2c-dev.h>
#include <sys/ioctl.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>

#define UMI_MAGIC 0x33494d55u
#define MSG_SAMPLE 9u
#define MSG_INFO 10u

/* LSM6DSV registers */
#define REG_FIFO_CTRL1 0x07
#define REG_FIFO_CTRL2 0x08
#define REG_FIFO_CTRL3 0x09
#define REG_FIFO_CTRL4 0x0a
#define REG_WHO_AM_I 0x0f
#define REG_CTRL1 0x10
#define REG_CTRL2 0x11
#define REG_CTRL3 0x12
#define REG_CTRL6 0x15
#define REG_CTRL7 0x16
#define REG_CTRL8 0x17
#define REG_CTRL9 0x18
#define REG_FIFO_STATUS1 0x1b
#define REG_FIFO_STATUS2 0x1c
#define REG_INTERNAL_FREQ_FINE 0x4f
#define REG_FUNCTIONS_ENABLE 0x50
#define REG_FIFO_DATA_OUT_TAG 0x78

#define WHO_AM_I_VALUE 0x70

#define CTRL3_SW_RESET 0x01
#define CTRL3_IF_INC 0x04
#define CTRL3_BDU 0x40
#define FUNCTIONS_TIMESTAMP_EN 0x40
#define CTRL7_LPF1_G_EN 0x01
#define CTRL9_LPF2_XL_EN 0x08
#define FIFO4_STREAM_MODE 0x06
#define FIFO4_BYPASS_MODE 0x00
#define FIFO4_TEMP_1HZ875 (0x1 << 4)
#define FIFO4_TS_DEC_1 (0x1 << 6)
#define FIFO_STATUS2_OVR_LATCHED 0x08
#define FIFO_STATUS2_OVR_IA 0x40

#define TAG_GY_NC 0x01
#define TAG_XL_NC 0x02
#define TAG_TEMPERATURE 0x03
#define TAG_TIMESTAMP 0x04

#define FIFO_WORD_BYTES 7
#define MAX_BURST_WORDS 32

/* Timestamp LSB per ST lsm6dsv_from_lsb_to_nsec; only used for the
 * provisional live estimate. The host fits the real mapping. */
#define TICK_NS_NOMINAL 21750.0

#define FLAG_OVERRUN 0x01u
#define FLAG_GY_MISSING 0x02u
#define FLAG_XL_MISSING 0x04u
#define FLAG_TS_EXTRAPOLATED 0x08u
#define FLAG_I2C_ERROR 0x10u

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int signum)
{
    (void)signum;
    g_stop = 1;
}

static size_t mp_append_uint(uint8_t *out, uint64_t value)
{
    size_t n = 0;
    if (value <= 0x7fu) {
        out[n++] = (uint8_t)value;
    } else if (value <= 0xffu) {
        out[n++] = 0xccu;
        out[n++] = (uint8_t)value;
    } else if (value <= 0xffffu) {
        out[n++] = 0xcdu;
        out[n++] = (uint8_t)(value >> 8);
        out[n++] = (uint8_t)value;
    } else if (value <= 0xffffffffu) {
        out[n++] = 0xceu;
        out[n++] = (uint8_t)(value >> 24);
        out[n++] = (uint8_t)(value >> 16);
        out[n++] = (uint8_t)(value >> 8);
        out[n++] = (uint8_t)value;
    } else {
        out[n++] = 0xcfu;
        for (int shift = 56; shift >= 0; shift -= 8) {
            out[n++] = (uint8_t)(value >> shift);
        }
    }
    return n;
}

static uint64_t monotonic_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

/* Combined write-register / read-bytes transaction. One I2C_RDWR ioctl so
 * the repeated start keeps the register pointer and no other bus user can
 * interleave between the pointer write and the data read. */
static int i2c_read_bytes(int fd, uint16_t addr, uint8_t reg, uint8_t *buf, uint16_t len)
{
    struct i2c_msg msgs[2];
    msgs[0].addr = addr; msgs[0].flags = 0; msgs[0].len = 1; msgs[0].buf = &reg;
    msgs[1].addr = addr; msgs[1].flags = I2C_M_RD; msgs[1].len = len; msgs[1].buf = buf;
    struct i2c_rdwr_ioctl_data data = { msgs, 2 };
    int r;
    do {
        r = ioctl(fd, I2C_RDWR, &data);
    } while (r < 0 && errno == EINTR);
    return r < 0 ? -1 : 0;
}

static int i2c_write_reg(int fd, uint16_t addr, uint8_t reg, uint8_t value)
{
    uint8_t out[2] = { reg, value };
    struct i2c_msg msg = { addr, 0, 2, out };
    struct i2c_rdwr_ioctl_data data = { &msg, 1 };
    int r;
    do {
        r = ioctl(fd, I2C_RDWR, &data);
    } while (r < 0 && errno == EINTR);
    return r < 0 ? -1 : 0;
}

static int i2c_read_reg(int fd, uint16_t addr, uint8_t reg, uint8_t *value)
{
    return i2c_read_bytes(fd, addr, reg, value, 1);
}

static void sleep_ms(long ms)
{
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
    while (nanosleep(&ts, &ts) < 0 && errno == EINTR) {
    }
}

static int tcp_listen(int port)
{
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        fprintf(stderr, "socket failed: %s\n", strerror(errno));
        return -1;
    }
    int one = 1;
    if (setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) < 0) {
        fprintf(stderr, "SO_REUSEADDR failed: %s\n", strerror(errno));
        close(lfd);
        return -1;
    }
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_ANY);
    sa.sin_port = htons((uint16_t)port);
    if (bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        fprintf(stderr, "bind :%d failed: %s\n", port, strerror(errno));
        close(lfd);
        return -1;
    }
    if (listen(lfd, 1) < 0) {
        fprintf(stderr, "listen failed: %s\n", strerror(errno));
        close(lfd);
        return -1;
    }
    int flags = fcntl(lfd, F_GETFL, 0);
    if (flags < 0 || fcntl(lfd, F_SETFL, flags | O_NONBLOCK) < 0) {
        fprintf(stderr, "set O_NONBLOCK failed: %s\n", strerror(errno));
        close(lfd);
        return -1;
    }
    return lfd;
}

static int write_all(int fd, const uint8_t *buf, size_t len)
{
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

/* Frame sink shared by sample and info frames: stdout, or a single TCP client
 * that is dropped on any write error / send timeout (never queued). */
#define SINK_BUFFER_BYTES 16384

struct sink {
    int listen_fd;
    int client_fd;
    uint64_t accept_errors;
    /* Frames are coalesced here and written once per poll: one syscall per
     * poll instead of one per sample keeps the daemon cheap on a board whose
     * CPU the vendor's video pipeline already saturates. */
    uint8_t buffer[SINK_BUFFER_BYTES];
    size_t pending;
    uint64_t dropped_bytes;
};

static void sink_emit(struct sink *s, const uint8_t *payload, size_t p)
{
    if (p > 256 || s->pending + 8 + p > SINK_BUFFER_BYTES) {
        s->dropped_bytes += 8 + p;
        return;
    }
    uint8_t *frame = s->buffer + s->pending;
    uint32_t size = (uint32_t)p;
    frame[0] = (uint8_t)UMI_MAGIC; frame[1] = (uint8_t)(UMI_MAGIC >> 8);
    frame[2] = (uint8_t)(UMI_MAGIC >> 16); frame[3] = (uint8_t)(UMI_MAGIC >> 24);
    frame[4] = (uint8_t)size; frame[5] = (uint8_t)(size >> 8);
    frame[6] = (uint8_t)(size >> 16); frame[7] = (uint8_t)(size >> 24);
    memcpy(frame + 8, payload, p);
    s->pending += 8 + p;
}

static void sink_flush(struct sink *s)
{
    size_t len = s->pending;
    s->pending = 0;
    if (len == 0 && s->listen_fd < 0) return;
    if (s->listen_fd < 0) {
        if (fwrite(s->buffer, 1, len, stdout) != len) g_stop = 1;
        fflush(stdout);
        return;
    }
    if (s->client_fd < 0) {
        int c = accept(s->listen_fd, NULL, NULL);
        if (c >= 0) {
            struct timeval snd_to = { 0, 200000 };
            if (setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &snd_to, sizeof(snd_to)) < 0) {
                fprintf(stderr, "SO_SNDTIMEO failed, dropping client: %s\n", strerror(errno));
                close(c);
            } else {
                s->client_fd = c;
                fprintf(stderr, "client connected\n");
            }
        } else if (errno != EAGAIN && errno != EWOULDBLOCK) {
            if ((s->accept_errors++ % 100u) == 0u)
                fprintf(stderr, "accept failed (count=%llu): %s\n",
                        (unsigned long long)s->accept_errors, strerror(errno));
        }
    }
    if (s->client_fd >= 0 && len > 0) {
        if (write_all(s->client_fd, s->buffer, len) != 0) {
            int saved = errno;
            close(s->client_fd);
            s->client_fd = -1;
            fprintf(stderr, "client dropped: %s\n", strerror(saved));
        }
    }
}

struct chip_config {
    uint8_t ctrl1, ctrl2, ctrl3, ctrl6, ctrl7, ctrl8, ctrl9, fifo_ctrl3, fifo_ctrl4, freq_fine, who;
};

static int odr_code(long hz)
{
    switch (hz) {
        case 120: return 0x6;
        case 240: return 0x7;
        case 480: return 0x8;
        case 960: return 0x9;
        default: return -1;
    }
}

static int gyro_fs_code(long dps)
{
    switch (dps) {
        case 125: return 0x0;
        case 250: return 0x1;
        case 500: return 0x2;
        case 1000: return 0x3;
        case 2000: return 0x4;
        case 4000: return 0xc;
        default: return -1;
    }
}

static int accel_fs_code(long g)
{
    switch (g) {
        case 2: return 0x0;
        case 4: return 0x1;
        case 8: return 0x2;
        case 16: return 0x3;
        default: return -1;
    }
}

/* Reset and configure the chip. Every write is read back; a mismatch is a
 * hard failure because a silently wrong full scale would corrupt every
 * downstream unit. */
static int chip_setup(int fd, uint16_t addr, long odr_hz, long gyro_dps, long accel_g, int gyro_lpf_bw,
                      struct chip_config *cfg)
{
    uint8_t v = 0;
    if (i2c_read_reg(fd, addr, REG_WHO_AM_I, &v) != 0) {
        fprintf(stderr, "WHO_AM_I read failed: %s\n", strerror(errno));
        return -1;
    }
    if (v != WHO_AM_I_VALUE) {
        fprintf(stderr, "WHO_AM_I 0x%02x, expected 0x%02x\n", v, WHO_AM_I_VALUE);
        return -1;
    }
    cfg->who = v;

    if (i2c_write_reg(fd, addr, REG_CTRL3, CTRL3_SW_RESET) != 0) return -1;
    for (int i = 0; i < 50; i++) {
        sleep_ms(2);
        if (i2c_read_reg(fd, addr, REG_CTRL3, &v) == 0 && !(v & CTRL3_SW_RESET)) break;
    }
    if (v & CTRL3_SW_RESET) {
        fprintf(stderr, "software reset did not complete\n");
        return -1;
    }

    int odr = odr_code(odr_hz), gfs = gyro_fs_code(gyro_dps), afs = accel_fs_code(accel_g);
    if (odr < 0 || gfs < 0 || afs < 0) {
        fprintf(stderr, "unsupported odr/full-scale\n");
        return -1;
    }

    struct { uint8_t reg, value; uint8_t *out; } writes[] = {
        { REG_CTRL3, CTRL3_BDU | CTRL3_IF_INC, &cfg->ctrl3 },
        { REG_CTRL6, (uint8_t)(gfs | ((gyro_lpf_bw & 0x7) << 4)), &cfg->ctrl6 },
        { REG_CTRL7, CTRL7_LPF1_G_EN, &cfg->ctrl7 },
        { REG_CTRL8, (uint8_t)afs, &cfg->ctrl8 },     /* LPF2 bandwidth bits 0: unused, LPF2 off */
        { REG_CTRL9, 0x00, &cfg->ctrl9 },             /* LPF2_XL_EN=0, no HP/slope */
        { REG_FIFO_CTRL1, 0x00, NULL },
        { REG_FIFO_CTRL2, 0x00, NULL },
        { REG_FIFO_CTRL3, (uint8_t)(odr | (odr << 4)), &cfg->fifo_ctrl3 },
        { REG_FIFO_CTRL4, FIFO4_BYPASS_MODE | FIFO4_TEMP_1HZ875 | FIFO4_TS_DEC_1, NULL },
    };
    for (size_t i = 0; i < sizeof(writes) / sizeof(writes[0]); i++) {
        if (i2c_write_reg(fd, addr, writes[i].reg, writes[i].value) != 0) {
            fprintf(stderr, "write 0x%02x failed: %s\n", writes[i].reg, strerror(errno));
            return -1;
        }
        if (i2c_read_reg(fd, addr, writes[i].reg, &v) != 0 || v != writes[i].value) {
            fprintf(stderr, "readback 0x%02x: wrote 0x%02x, read 0x%02x\n", writes[i].reg, writes[i].value, v);
            return -1;
        }
        if (writes[i].out) *writes[i].out = v;
    }

    /* Timestamp counter on (read-modify-write; other bits are interrupt enables). */
    if (i2c_read_reg(fd, addr, REG_FUNCTIONS_ENABLE, &v) != 0) return -1;
    if (i2c_write_reg(fd, addr, REG_FUNCTIONS_ENABLE, v | FUNCTIONS_TIMESTAMP_EN) != 0) return -1;
    if (i2c_read_reg(fd, addr, REG_FUNCTIONS_ENABLE, &v) != 0 || !(v & FUNCTIONS_TIMESTAMP_EN)) {
        fprintf(stderr, "TIMESTAMP_EN did not stick (0x%02x)\n", v);
        return -1;
    }

    /* Start the sensors, then switch the FIFO from bypass to stream so it
     * starts empty. */
    if (i2c_write_reg(fd, addr, REG_CTRL1, (uint8_t)odr) != 0) return -1;
    if (i2c_write_reg(fd, addr, REG_CTRL2, (uint8_t)odr) != 0) return -1;
    if (i2c_read_reg(fd, addr, REG_CTRL1, &cfg->ctrl1) != 0 || cfg->ctrl1 != odr) return -1;
    if (i2c_read_reg(fd, addr, REG_CTRL2, &cfg->ctrl2) != 0 || cfg->ctrl2 != odr) return -1;
    sleep_ms(20);
    uint8_t fifo4 = FIFO4_STREAM_MODE | FIFO4_TEMP_1HZ875 | FIFO4_TS_DEC_1;
    if (i2c_write_reg(fd, addr, REG_FIFO_CTRL4, fifo4) != 0) return -1;
    if (i2c_read_reg(fd, addr, REG_FIFO_CTRL4, &cfg->fifo_ctrl4) != 0 || cfg->fifo_ctrl4 != fifo4) return -1;
    if (i2c_read_reg(fd, addr, REG_INTERNAL_FREQ_FINE, &cfg->freq_fine) != 0) return -1;
    return 0;
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --bus N         i2c bus number (default 5)\n"
            "  --addr A        LSM6DSV i2c address (default 0x6a)\n"
            "  --odr HZ        accel and gyro ODR: 120|240|480|960 (default 240)\n"
            "  --gyro-fs DPS   125|250|500|1000|2000|4000 (default 2000)\n"
            "  --accel-fs G    2|4|8|16 (default 8)\n"
            "  --gyro-lpf N    gyro LPF1 bandwidth code 0..7 (default 2)\n"
            "  --rate-hz R     FIFO polling rate (default 100)\n"
            "  --burst N       FIFO words per I2C read, 1..32 (default 1; >1 needs FIFO address rounding)\n"
            "  --stream S      UMI stream id (default 14700)\n"
            "  --duration N    seconds, 0 = forever (default 0)\n"
            "  --tcp-port N    serve frames on TCP port N (default 0 = stdout)\n"
            "  --nice N        lower scheduling priority by N (default 10; 0 = unchanged)\n"
            "  --status-s N    stderr status line every N seconds, and at once on any new error (default 60)\n",
            prog);
}

int main(int argc, char **argv)
{
    long bus = 5, addr = 0x6a, odr_hz = 240, gyro_dps = 2000, accel_g = 8, gyro_lpf = 2;
    long rate_hz = 100, burst = 1, stream = 14700, tcp_port = 0, niceness = 10, status_s = 60;
    double duration_s = 0.0;

    static struct option long_opts[] = {
        {"bus", required_argument, NULL, 'b'}, {"addr", required_argument, NULL, 'a'},
        {"odr", required_argument, NULL, 'o'}, {"gyro-fs", required_argument, NULL, 'g'},
        {"accel-fs", required_argument, NULL, 'x'}, {"gyro-lpf", required_argument, NULL, 'l'},
        {"rate-hz", required_argument, NULL, 'r'}, {"burst", required_argument, NULL, 'n'},
        {"stream", required_argument, NULL, 's'}, {"duration", required_argument, NULL, 'd'},
        {"tcp-port", required_argument, NULL, 't'}, {"nice", required_argument, NULL, 'N'},
        {"status-s", required_argument, NULL, 'S'},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0},
    };
    int opt;
    while ((opt = getopt_long(argc, argv, "b:a:o:g:x:l:r:n:s:d:t:N:S:h", long_opts, NULL)) != -1) {
        switch (opt) {
            case 'b': bus = strtol(optarg, NULL, 0); break;
            case 'a': addr = strtol(optarg, NULL, 0); break;
            case 'o': odr_hz = strtol(optarg, NULL, 0); break;
            case 'g': gyro_dps = strtol(optarg, NULL, 0); break;
            case 'x': accel_g = strtol(optarg, NULL, 0); break;
            case 'l': gyro_lpf = strtol(optarg, NULL, 0); break;
            case 'r': rate_hz = strtol(optarg, NULL, 0); break;
            case 'n': burst = strtol(optarg, NULL, 0); break;
            case 's': stream = strtol(optarg, NULL, 0); break;
            case 'd': duration_s = strtod(optarg, NULL); break;
            case 't': tcp_port = strtol(optarg, NULL, 0); break;
            case 'N': niceness = strtol(optarg, NULL, 0); break;
            case 'S': status_s = strtol(optarg, NULL, 0); break;
            case 'h': usage(argv[0]); return 0;
            default: usage(argv[0]); return 2;
        }
    }
    if (rate_hz <= 0 || burst < 1 || burst > MAX_BURST_WORDS || tcp_port < 0 || tcp_port > 65535 ||
        gyro_lpf < 0 || gyro_lpf > 7) {
        usage(argv[0]);
        return 2;
    }

    if (niceness > 0 && nice((int)niceness) == -1 && errno != 0) {
        fprintf(stderr, "nice(%ld) failed: %s\n", niceness, strerror(errno));
    }

    char dev_path[64];
    snprintf(dev_path, sizeof(dev_path), "/dev/i2c-%ld", bus);
    int fd = open(dev_path, O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "open %s failed: %s\n", dev_path, strerror(errno));
        return 1;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    struct chip_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (chip_setup(fd, (uint16_t)addr, odr_hz, gyro_dps, accel_g, (int)gyro_lpf, &cfg) != 0) {
        close(fd);
        return 1;
    }
    fprintf(stderr, "LSM6DSV ready: odr=%ld Hz gyro=%ld dps accel=%ld g freq_fine=%d ctrl6=0x%02x ctrl8=0x%02x\n",
            odr_hz, gyro_dps, accel_g, (int8_t)cfg.freq_fine, cfg.ctrl6, cfg.ctrl8);

    struct sink sink;
    memset(&sink, 0, sizeof(sink));
    sink.listen_fd = -1; sink.client_fd = -1;
    if (tcp_port > 0) {
        sink.listen_fd = tcp_listen((int)tcp_port);
        if (sink.listen_fd < 0) {
            close(fd);
            return 1;
        }
    }

    const double period_us = 1e6 / (double)odr_hz;
    const long poll_ns = 1000000000L / rate_hz;
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    const uint64_t start_us = monotonic_us();
    const uint64_t duration_us = duration_s > 0.0 ? (uint64_t)(duration_s * 1e6) : 0;

    uint64_t sequence = 0, info_sequence = 0, overrun_count = 0, i2c_errors = 0, parity_errors = 0;
    uint64_t next_info_us = start_us;
    unsigned fifo_max_words = 0, status_max_words = 0;
    uint64_t info_ticks = 0, printed_errors = 0;
    if (status_s < 1) status_s = 1;

    /* Group under assembly: all FIFO words sharing one TAG_CNT belong to one
     * ODR slot. Kept across reads because a slot can straddle two polls. */
    int group_open = 0;
    unsigned group_cnt = 0;
    int have_gy = 0, have_xl = 0, have_ts = 0;
    int16_t gy[3] = {0, 0, 0}, xl[3] = {0, 0, 0};
    uint32_t ts = 0, last_ts = 0;
    int have_last_ts = 0;
    int16_t temp_raw = 0;
    unsigned group_flags = 0;

    uint8_t words[MAX_BURST_WORDS * FIFO_WORD_BYTES];
    uint8_t payload[256];

    while (!g_stop) {
        uint64_t now = monotonic_us();
        if (duration_us != 0 && now - start_us >= duration_us) break;

        uint8_t status[2] = {0, 0};
        unsigned read_flags = 0;
        unsigned pending = 0;
        if (i2c_read_bytes(fd, (uint16_t)addr, REG_FIFO_STATUS1, status, 2) != 0) {
            i2c_errors++;
            read_flags |= FLAG_I2C_ERROR;
        } else {
            pending = (unsigned)status[0] | ((unsigned)(status[1] & 0x01) << 8);
            if (status[1] & (FIFO_STATUS2_OVR_LATCHED | FIFO_STATUS2_OVR_IA)) {
                overrun_count++;
                read_flags |= FLAG_OVERRUN;
            }
            if (pending > fifo_max_words) fifo_max_words = pending;
        }

        /* Drain everything that was pending at the status read. Later words
         * wait for the next poll so `words_in_read` is a consistent count. */
        unsigned remaining = pending;
        while (remaining > 0 && !g_stop) {
            unsigned n = remaining < (unsigned)burst ? remaining : (unsigned)burst;
            if (i2c_read_bytes(fd, (uint16_t)addr, REG_FIFO_DATA_OUT_TAG, words, (uint16_t)(n * FIFO_WORD_BYTES)) != 0) {
                i2c_errors++;
                read_flags |= FLAG_I2C_ERROR;
                break;
            }
            uint64_t read_us = monotonic_us();
            for (unsigned w = 0; w < n; w++) {
                const uint8_t *word = words + w * FIFO_WORD_BYTES;
                uint8_t tag = word[0];
                unsigned sensor = tag >> 3, cnt = (tag >> 1) & 0x3;
                /* TAG_PARITY: the tag byte carries even parity. Count, don't drop. */
                unsigned bits = tag;
                bits ^= bits >> 4; bits ^= bits >> 2; bits ^= bits >> 1;
                if (bits & 1u) parity_errors++;
                if (sensor == 0) continue; /* FIFO_EMPTY: nothing more this read */

                if (group_open && cnt != group_cnt) {
                    /* Emit the finished slot. */
                    unsigned flags = group_flags | read_flags;
                    uint32_t chip_ticks;
                    if (have_ts) {
                        chip_ticks = ts;
                    } else {
                        chip_ticks = have_last_ts ? last_ts + (uint32_t)(period_us * 1000.0 / TICK_NS_NOMINAL + 0.5) : 0;
                        flags |= FLAG_TS_EXTRAPOLATED;
                    }
                    if (!have_gy) flags |= FLAG_GY_MISSING;
                    if (!have_xl) flags |= FLAG_XL_MISSING;
                    last_ts = chip_ticks; have_last_ts = 1;
                    /* Provisional board time: this slot's words were among the
                     * `n` just read; older words in the read are older slots.
                     * Each slot is up to 3 words (gy, xl, ts). */
                    double slots_back = (double)(n - 1 - w) / 3.0;
                    uint64_t est_us = read_us - (uint64_t)((slots_back + 0.5) * period_us);

                    size_t p = 0;
                    payload[p++] = 0x80u | 15u;
                    p += mp_append_uint(payload + p, 1); p += mp_append_uint(payload + p, (uint64_t)stream);
                    p += mp_append_uint(payload + p, 2); p += mp_append_uint(payload + p, MSG_SAMPLE);
                    p += mp_append_uint(payload + p, 3); p += mp_append_uint(payload + p, sequence);
                    p += mp_append_uint(payload + p, 4); p += mp_append_uint(payload + p, est_us);
                    p += mp_append_uint(payload + p, 100); p += mp_append_uint(payload + p, chip_ticks);
                    p += mp_append_uint(payload + p, 101); p += mp_append_uint(payload + p, read_us);
                    p += mp_append_uint(payload + p, 102); p += mp_append_uint(payload + p, w);
                    p += mp_append_uint(payload + p, 103); p += mp_append_uint(payload + p, n);
                    p += mp_append_uint(payload + p, 104); p += mp_append_uint(payload + p, (uint16_t)gy[0]);
                    p += mp_append_uint(payload + p, 105); p += mp_append_uint(payload + p, (uint16_t)gy[1]);
                    p += mp_append_uint(payload + p, 106); p += mp_append_uint(payload + p, (uint16_t)gy[2]);
                    p += mp_append_uint(payload + p, 107); p += mp_append_uint(payload + p, (uint16_t)xl[0]);
                    p += mp_append_uint(payload + p, 108); p += mp_append_uint(payload + p, (uint16_t)xl[1]);
                    p += mp_append_uint(payload + p, 109); p += mp_append_uint(payload + p, (uint16_t)xl[2]);
                    p += mp_append_uint(payload + p, 110); p += mp_append_uint(payload + p, (uint16_t)temp_raw);
                    sink_emit(&sink, payload, p);
                    /* 111=flags and 112=tag_cnt ride in a second small map only
                     * when non-trivial, to keep the sample map at 15 entries. */
                    if (flags != 0) {
                        p = 0;
                        payload[p++] = 0x80u | 5u;
                        p += mp_append_uint(payload + p, 1); p += mp_append_uint(payload + p, (uint64_t)stream);
                        p += mp_append_uint(payload + p, 2); p += mp_append_uint(payload + p, 11u);
                        p += mp_append_uint(payload + p, 3); p += mp_append_uint(payload + p, sequence);
                        p += mp_append_uint(payload + p, 111); p += mp_append_uint(payload + p, flags);
                        p += mp_append_uint(payload + p, 112); p += mp_append_uint(payload + p, group_cnt);
                        sink_emit(&sink, payload, p);
                    }
                    sequence++;
                    group_open = 0;
                }
                if (!group_open) {
                    group_open = 1; group_cnt = cnt;
                    have_gy = have_xl = have_ts = 0;
                    group_flags = 0;
                }
                switch (sensor) {
                    case TAG_GY_NC:
                        gy[0] = (int16_t)(word[1] | (word[2] << 8));
                        gy[1] = (int16_t)(word[3] | (word[4] << 8));
                        gy[2] = (int16_t)(word[5] | (word[6] << 8));
                        have_gy = 1;
                        break;
                    case TAG_XL_NC:
                        xl[0] = (int16_t)(word[1] | (word[2] << 8));
                        xl[1] = (int16_t)(word[3] | (word[4] << 8));
                        xl[2] = (int16_t)(word[5] | (word[6] << 8));
                        have_xl = 1;
                        break;
                    case TAG_TIMESTAMP:
                        ts = (uint32_t)word[1] | ((uint32_t)word[2] << 8) | ((uint32_t)word[3] << 16) | ((uint32_t)word[4] << 24);
                        have_ts = 1;
                        break;
                    case TAG_TEMPERATURE:
                        temp_raw = (int16_t)(word[1] | (word[2] << 8));
                        break;
                    default:
                        break; /* CFG_CHANGE and anything else: ignore */
                }
            }
            remaining -= n;
        }

        if (now >= next_info_us) {
            next_info_us = now + 1000000u;
            size_t p = 0;
            payload[p++] = 0x80u | 15u;
            p += mp_append_uint(payload + p, 1); p += mp_append_uint(payload + p, (uint64_t)stream);
            p += mp_append_uint(payload + p, 2); p += mp_append_uint(payload + p, MSG_INFO);
            p += mp_append_uint(payload + p, 3); p += mp_append_uint(payload + p, info_sequence++);
            p += mp_append_uint(payload + p, 4); p += mp_append_uint(payload + p, now);
            p += mp_append_uint(payload + p, 100); p += mp_append_uint(payload + p, cfg.who);
            p += mp_append_uint(payload + p, 101); p += mp_append_uint(payload + p, cfg.ctrl1);
            p += mp_append_uint(payload + p, 102); p += mp_append_uint(payload + p, cfg.ctrl2);
            p += mp_append_uint(payload + p, 103); p += mp_append_uint(payload + p, cfg.ctrl3);
            p += mp_append_uint(payload + p, 104); p += mp_append_uint(payload + p, cfg.ctrl6);
            p += mp_append_uint(payload + p, 105); p += mp_append_uint(payload + p, cfg.ctrl7);
            p += mp_append_uint(payload + p, 106); p += mp_append_uint(payload + p, cfg.ctrl8);
            p += mp_append_uint(payload + p, 107); p += mp_append_uint(payload + p, cfg.ctrl9);
            p += mp_append_uint(payload + p, 108); p += mp_append_uint(payload + p, cfg.fifo_ctrl3);
            p += mp_append_uint(payload + p, 109); p += mp_append_uint(payload + p, cfg.fifo_ctrl4);
            p += mp_append_uint(payload + p, 110); p += mp_append_uint(payload + p, cfg.freq_fine);
            sink_emit(&sink, payload, p);
            p = 0;
            payload[p++] = 0x80u | 7u;
            p += mp_append_uint(payload + p, 1); p += mp_append_uint(payload + p, (uint64_t)stream);
            p += mp_append_uint(payload + p, 2); p += mp_append_uint(payload + p, 12u);
            p += mp_append_uint(payload + p, 3); p += mp_append_uint(payload + p, info_sequence);
            p += mp_append_uint(payload + p, 111); p += mp_append_uint(payload + p, overrun_count);
            p += mp_append_uint(payload + p, 112); p += mp_append_uint(payload + p, i2c_errors);
            p += mp_append_uint(payload + p, 113); p += mp_append_uint(payload + p, fifo_max_words);
            p += mp_append_uint(payload + p, 114); p += mp_append_uint(payload + p, parity_errors);
            sink_emit(&sink, payload, p);
            /* stderr is a log file on a small flash partition when started at boot:
             * print every status_s seconds, and immediately whenever an error counter moves. */
            if (fifo_max_words > status_max_words) status_max_words = fifo_max_words;
            uint64_t errors = overrun_count + i2c_errors + parity_errors + sink.dropped_bytes;
            if (info_ticks++ % (uint64_t)status_s == 0 || errors != printed_errors) {
                fprintf(stderr, "t=%llus samples=%llu pending_max=%u overruns=%llu i2c_errors=%llu parity_errors=%llu sink_dropped=%llu\n",
                        (unsigned long long)((now - start_us) / 1000000u), (unsigned long long)sequence, status_max_words,
                        (unsigned long long)overrun_count, (unsigned long long)i2c_errors, (unsigned long long)parity_errors,
                        (unsigned long long)sink.dropped_bytes);
                printed_errors = errors; status_max_words = 0;
            }
            fifo_max_words = 0;
        }

        sink_flush(&sink);

        next.tv_nsec += poll_ns;
        while (next.tv_nsec >= 1000000000L) {
            next.tv_nsec -= 1000000000L;
            next.tv_sec += 1;
        }
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL) == EINTR && !g_stop) {
        }
    }

    sink_flush(&sink);
    /* Leave the chip quiet for whoever comes next. */
    i2c_write_reg(fd, (uint16_t)addr, REG_FIFO_CTRL4, FIFO4_BYPASS_MODE);
    i2c_write_reg(fd, (uint16_t)addr, REG_CTRL1, 0x00);
    i2c_write_reg(fd, (uint16_t)addr, REG_CTRL2, 0x00);
    if (sink.client_fd >= 0) close(sink.client_fd);
    if (sink.listen_fd >= 0) close(sink.listen_fd);
    close(fd);
    fflush(stdout);
    return 0;
}
