/*
 * enc_daemon.c - Minimal board-native AS5600 encoder daemon.
 *
 * Reads one or more AS5600 magnetic rotary encoders, one per /dev/i2c-N bus,
 * and emits one UMI frame per encoder per sample cycle, on stdout or to one TCP
 * client. Timestamps come from CLOCK_MONOTONIC, taken right after each read, so
 * they share the camera/IMU board-clock domain.
 *
 *   --bus N [--id I]       one encoder; frames carry encoder_id I (default 0)
 *   --buses 6,7,8,9,10     several encoders (the glove); frames carry
 *                          encoder_id = the bus number
 *
 * Each sample is two combined I2C transactions (I2C_RDWR: register write,
 * repeated start, read): the status byte at 0x0b and the 12-bit raw angle as
 * one 2-byte read at 0x0c..0x0d, so the angle's two bytes cannot tear and
 * another process using the same bus (busybox i2cget during calibration)
 * cannot move the register pointer in between. Adapters without plain I2C
 * support fall back to the equivalent SMBus byte and word reads.
 *
 * Wire format (must match the C++ decoder in umi_protocol.cpp):
 *   8-byte prefix: magic uint32 LE (0x33494d55) + payload_size uint32 LE
 *   payload: msgpack fixmap keyed by unsigned ints, smallest-width uints:
 *     1=stream_id 2=message_type(8) 3=sequence 4=timestamp_us
 *     100=encoder_id 101=raw_counts 102=status 103=read_ok
 *
 * No libi2c dependency: register reads are write(reg) then read(val).
 * Designed to link with -static for the armv7l board.
 */

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <linux/i2c-dev.h>
#include <linux/i2c.h>
#include <sys/ioctl.h>
#include <sys/resource.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>

#define UMI_MAGIC 0x33494d55u
#define UMI_MESSAGE_TYPE 8u /* encoder sample */

#define AS5600_REG_STATUS 0x0b
#define AS5600_REG_RAW_HI 0x0c
#define AS5600_REG_RAW_LO 0x0d
#define AS5600_RAW_MASK 0x0fff

#define MAX_ENCODERS 8

#define STATUS_READ_FAIL 0xffu
#define RAW_INVALID 0xffffu /* impossible >4095 sentinel on read failure */

/* Set by the SIGINT/SIGTERM handler so the main loop can exit cleanly,
 * closing the i2c fd and flushing stdout instead of dying mid-frame. */
static volatile sig_atomic_t g_stop = 0;

static void on_signal(int signum)
{
    (void)signum;
    g_stop = 1;
}

/* Append a msgpack unsigned int using the smallest-width encoding. This
 * mirrors append_uint() in umi_protocol.cpp exactly so the C++ reader
 * (which expects minimal-width uints) decodes it. */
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

/* Create a non-blocking listening TCP socket bound to INADDR_ANY:port.
 * Numeric bind only (no getaddrinfo/DNS) to stay static-link clean. The
 * listen socket is kept non-blocking so accept() in the main loop never
 * stalls the 100 Hz encoder cadence. Returns the listen fd, or -1 on error
 * (with a message already printed to stderr). */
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

    /* Keep the listen socket non-blocking so accept() returns EAGAIN
     * immediately when no client is pending. */
    int flags = fcntl(lfd, F_GETFL, 0);
    if (flags < 0 || fcntl(lfd, F_SETFL, flags | O_NONBLOCK) < 0) {
        fprintf(stderr, "set O_NONBLOCK failed: %s\n", strerror(errno));
        close(lfd);
        return -1;
    }

    return lfd;
}

/* Write exactly len bytes to fd, handling short writes and retrying EINTR
 * (a delivered signal is not a transport error). Returns 0 on full write,
 * -1 on a hard error (errno preserved) so the caller can drop the client. A
 * blocked write surfaces as EAGAIN/EWOULDBLOCK because the client socket has
 * SO_SNDTIMEO set; the caller treats that as a stuck client and drops it. */
static int write_all(int fd, const uint8_t *buf, size_t len)
{
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

/* One encoder: its bus, the fd, how it is read, and its error bookkeeping. */
struct encoder {
    long bus;
    long id;          /* encoder_id written into its frames */
    int fd;
    int use_rdwr;     /* 1: I2C_RDWR combined transactions; 0: SMBus ioctls */
    uint64_t sequence;
    uint64_t reads;
    uint64_t failures;        /* total */
    uint64_t failure_run;     /* consecutive, reset by a good read */
    uint64_t next_report;     /* log the run when it reaches 1, 10, 100, ... */
};

static int rdwr_read(int fd, uint16_t addr, uint8_t reg, uint8_t *buf, uint16_t len)
{
    struct i2c_msg msgs[2];
    msgs[0].addr = addr;
    msgs[0].flags = 0;
    msgs[0].len = 1;
    msgs[0].buf = &reg;
    msgs[1].addr = addr;
    msgs[1].flags = I2C_M_RD;
    msgs[1].len = len;
    msgs[1].buf = buf;
    struct i2c_rdwr_ioctl_data data;
    data.msgs = msgs;
    data.nmsgs = 2;
    int r;
    do {
        r = ioctl(fd, I2C_RDWR, &data);
    } while (r < 0 && errno == EINTR);
    return r == 2 ? 0 : -1;
}

/* SMBus read via the raw ioctl (no libi2c): size is I2C_SMBUS_BYTE_DATA or
 * I2C_SMBUS_WORD_DATA. Word data arrives low byte first, i.e. register reg in
 * the low byte and reg + 1 in the high byte. */
static int smbus_read(int fd, uint8_t reg, int size, uint16_t *value)
{
    union i2c_smbus_data d;
    struct i2c_smbus_ioctl_data args;
    args.read_write = I2C_SMBUS_READ;
    args.command = reg;
    args.size = size;
    args.data = &d;
    int r;
    do {
        r = ioctl(fd, I2C_SMBUS, &args);
    } while (r < 0 && errno == EINTR);
    if (r < 0) {
        return -1;
    }
    *value = size == I2C_SMBUS_WORD_DATA ? d.word : d.byte;
    return 0;
}

/* Status byte and 12-bit raw angle. Returns 0 on success, -1 on a bus failure. */
static int read_sample(const struct encoder *e, uint16_t addr, uint8_t *status, uint16_t *raw)
{
    if (e->use_rdwr) {
        uint8_t st = 0, angle[2] = {0, 0};
        if (rdwr_read(e->fd, addr, AS5600_REG_STATUS, &st, 1) != 0) return -1;
        if (rdwr_read(e->fd, addr, AS5600_REG_RAW_HI, angle, 2) != 0) return -1;
        *status = st;
        *raw = (uint16_t)(((angle[0] & 0x0f) << 8) | angle[1]) & AS5600_RAW_MASK;
        return 0;
    }
    uint16_t st = 0, word = 0;
    if (smbus_read(e->fd, AS5600_REG_STATUS, I2C_SMBUS_BYTE_DATA, &st) != 0) return -1;
    if (smbus_read(e->fd, AS5600_REG_RAW_HI, I2C_SMBUS_WORD_DATA, &word) != 0) return -1;
    *status = (uint8_t)st;
    *raw = (uint16_t)(((word & 0x0f) << 8) | (word >> 8)) & AS5600_RAW_MASK;
    return 0;
}

/* Parse "6,7,8,9,10" into buses[]. Returns the count, or -1 on bad input. */
static int parse_bus_list(const char *text, long *buses, int max)
{
    int n = 0;
    const char *p = text;
    while (*p) {
        char *end;
        long b = strtol(p, &end, 0);
        if (end == p || b < 0 || b > 255 || n >= max) {
            return -1;
        }
        for (int i = 0; i < n; i++) {
            if (buses[i] == b) return -1;   /* the same bus twice is a config error */
        }
        buses[n++] = b;
        p = end;
        if (*p == ',') {
            p++;
        } else if (*p) {
            return -1;
        }
    }
    return n;
}

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [--bus N | --buses N,N,...] [--addr A] [--id I] [--rate-hz R] [--stream S]\n"
            "  --bus      i2c bus number of a single encoder (default 10)\n"
            "  --buses    comma-separated buses, one encoder each (at most %d);\n"
            "             frames then carry encoder_id = bus number\n"
            "  --addr     AS5600 i2c address (default 0x36)\n"
            "  --id       encoder id reported in frames with --bus (default 0)\n"
            "  --rate-hz  sample rate per encoder in Hz (default 100)\n"
            "  --stream   UMI stream id (default 14600)\n"
            "  --duration run for N seconds then exit cleanly (default 0 = forever)\n"
            "  --tcp-port serve frames over TCP on port N instead of stdout\n"
            "             (default 0 = write to stdout)\n"
            "  --nice     raise the niceness by N (default 0), so the camera app keeps the CPU\n"
            "  --rt-priority  run under SCHED_FIFO at priority N (1..99; default 0 = off). The\n"
            "             board has one core: at nice 10 the daemon lost it for 20-60 ms at a\n"
            "             time while the cameras streamed (2026-11-13). Overrides --nice.\n"
            "  --status-s print per-encoder counts to stderr every S seconds (default 0 = off)\n",
            prog, MAX_ENCODERS);
}

static void log_failure(struct encoder *e)
{
    e->failures++;
    e->failure_run++;
    if (e->failure_run >= e->next_report) {
        fprintf(stderr, "bus %ld: %llu consecutive read failures (%s)\n", e->bus,
                (unsigned long long)e->failure_run, strerror(errno));
        e->next_report *= 10;   /* 1, 10, 100, ...: a missing encoder cannot flood the log */
    }
}

static void log_success(struct encoder *e)
{
    if (e->failure_run > 0) {
        fprintf(stderr, "bus %ld: reading again after %llu failures\n", e->bus,
                (unsigned long long)e->failure_run);
    }
    e->failure_run = 0;
    e->next_report = 1;
    e->reads++;
}

int main(int argc, char **argv)
{
    long bus = 10;
    const char *bus_list = NULL;
    long addr = 0x36;
    long id = 0;
    long rate_hz = 100;
    long stream = 14600;
    double duration_s = 0.0; /* 0 = run forever */
    long tcp_port = 0;       /* 0 = write frames to stdout */
    long nice_inc = 0;
    long rt_priority = 0;
    double status_s = 0.0;

    static struct option long_opts[] = {
        {"bus", required_argument, NULL, 'b'},
        {"buses", required_argument, NULL, 'B'},
        {"addr", required_argument, NULL, 'a'},
        {"id", required_argument, NULL, 'i'},
        {"rate-hz", required_argument, NULL, 'r'},
        {"stream", required_argument, NULL, 's'},
        {"duration", required_argument, NULL, 'd'},
        {"tcp-port", required_argument, NULL, 't'},
        {"nice", required_argument, NULL, 'n'},
        {"status-s", required_argument, NULL, 'S'},
        {"rt-priority", required_argument, NULL, 'R'},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0},
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "b:B:a:i:r:s:d:t:n:S:R:h", long_opts, NULL)) != -1) {
        switch (opt) {
            case 'b': bus = strtol(optarg, NULL, 0); break;
            case 'B': bus_list = optarg; break;
            case 'a': addr = strtol(optarg, NULL, 0); break;
            case 'i': id = strtol(optarg, NULL, 0); break;
            case 'r': rate_hz = strtol(optarg, NULL, 0); break;
            case 's': stream = strtol(optarg, NULL, 0); break;
            case 'd': duration_s = strtod(optarg, NULL); break;
            case 't': tcp_port = strtol(optarg, NULL, 0); break;
            case 'n': nice_inc = strtol(optarg, NULL, 0); break;
            case 'S': status_s = strtod(optarg, NULL); break;
            case 'R': rt_priority = strtol(optarg, NULL, 0); break;
            case 'h': usage(argv[0]); return 0;
            default: usage(argv[0]); return 2;
        }
    }

    if (rate_hz <= 0 || rate_hz > 1000) {
        fprintf(stderr, "rate-hz must be in 1..1000\n");
        return 2;
    }
    if (rt_priority < 0 || rt_priority > 99) {
        fprintf(stderr, "rt-priority must be in 0..99\n");
        return 2;
    }
    if (tcp_port < 0 || tcp_port > 65535) {
        fprintf(stderr, "tcp-port must be in 0..65535\n");
        return 2;
    }
    if (addr < 0x03 || addr > 0x77) {
        fprintf(stderr, "addr must be a 7-bit i2c address\n");
        return 2;
    }

    long buses[MAX_ENCODERS];
    int count;
    if (bus_list != NULL) {
        count = parse_bus_list(bus_list, buses, MAX_ENCODERS);
        if (count <= 0) {
            fprintf(stderr, "--buses must be 1..%d distinct bus numbers, e.g. 6,7,8,9,10\n",
                    MAX_ENCODERS);
            return 2;
        }
    } else {
        buses[0] = bus;
        count = 1;
    }

    if (rt_priority > 0) {
        struct sched_param sp;
        memset(&sp, 0, sizeof(sp));
        sp.sched_priority = (int)rt_priority;
        if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) {
            fprintf(stderr, "SCHED_FIFO %ld failed: %s\n", rt_priority, strerror(errno));
        } else {
            fprintf(stderr, "scheduling: SCHED_FIFO priority %ld\n", rt_priority);
            nice_inc = 0;
        }
    }
    if (nice_inc != 0) {
        errno = 0;
        if (nice((int)nice_inc) == -1 && errno != 0) {
            fprintf(stderr, "nice %ld failed: %s\n", nice_inc, strerror(errno));
        }
    }

    struct encoder enc[MAX_ENCODERS];
    memset(enc, 0, sizeof(enc));
    for (int i = 0; i < count; i++) {
        struct encoder *e = &enc[i];
        e->bus = buses[i];
        e->id = bus_list != NULL ? buses[i] : id;
        e->next_report = 1;
        char dev_path[64];
        snprintf(dev_path, sizeof(dev_path), "/dev/i2c-%ld", e->bus);
        e->fd = open(dev_path, O_RDWR);
        if (e->fd < 0) {
            fprintf(stderr, "open %s failed: %s\n", dev_path, strerror(errno));
            return 1;
        }
        unsigned long funcs = 0;
        if (ioctl(e->fd, I2C_FUNCS, &funcs) < 0) {
            funcs = 0;
        }
        e->use_rdwr = (funcs & I2C_FUNC_I2C) != 0;
        if (!e->use_rdwr) {
            if (!(funcs & I2C_FUNC_SMBUS_READ_BYTE_DATA) || !(funcs & I2C_FUNC_SMBUS_READ_WORD_DATA)) {
                fprintf(stderr, "bus %ld supports neither plain I2C nor SMBus byte/word reads\n", e->bus);
                return 1;
            }
            if (ioctl(e->fd, I2C_SLAVE, addr) < 0) {
                fprintf(stderr, "bus %ld: ioctl I2C_SLAVE 0x%02lx failed: %s\n", e->bus, addr,
                        strerror(errno));
                return 1;
            }
        }
        fprintf(stderr, "bus %ld: encoder_id %ld, %s reads\n", e->bus, e->id,
                e->use_rdwr ? "I2C_RDWR" : "SMBus");
    }

    /* Install SIGINT/SIGTERM handlers for a clean shutdown. No SA_RESTART:
     * blocking syscalls return EINTR so the loop notices g_stop promptly
     * (the read helpers retry EINTR themselves). */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    int listen_fd = -1;
    int client_fd = -1;
    if (tcp_port > 0) {
        /* A client that disconnects mid-write must surface as an EPIPE
         * write error we can handle, never a SIGPIPE that kills the daemon. */
        signal(SIGPIPE, SIG_IGN);
        listen_fd = tcp_listen((int)tcp_port);
        if (listen_fd < 0) {
            return 1;
        }
    }

    const long period_ns = 1000000000L / rate_hz;
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);

    const uint64_t start_us = monotonic_us();
    const uint64_t duration_us = duration_s > 0.0 ? (uint64_t)(duration_s * 1e6) : 0;
    const uint64_t status_us = status_s > 0.0 ? (uint64_t)(status_s * 1e6) : 0;
    uint64_t next_status_us = start_us + status_us;
    uint64_t accept_error_count = 0;
    uint64_t frames_dropped = 0;   /* no client connected */
    /* Timing since the last status line: the longest gap between two cycles'
     * first reads, cycles over two periods late, and deadlines skipped. */
    uint64_t prev_cycle_us = 0, max_gap_us = 0, late_cycles = 0, skipped_cycles = 0;

    uint8_t payload[160];
    /* One cycle's frames are sent in one write, so a client sees all encoders
     * of a cycle together and the loop makes one syscall per cycle. */
    uint8_t batch[MAX_ENCODERS * (8 + sizeof(payload))];

    while (!g_stop) {
        size_t batch_len = 0;
        uint64_t now_us = 0;
        const uint64_t cycle_us = monotonic_us();
        if (prev_cycle_us != 0) {
            const uint64_t gap_us = cycle_us - prev_cycle_us;
            if (gap_us > max_gap_us) max_gap_us = gap_us;
            if (gap_us > 2u * (uint64_t)(period_ns / 1000)) late_cycles++;
        }
        prev_cycle_us = cycle_us;
        for (int i = 0; i < count; i++) {
            struct encoder *e = &enc[i];
            uint8_t status;
            uint16_t raw;
            uint8_t read_ok;
            if (read_sample(e, (uint16_t)addr, &status, &raw) == 0) {
                read_ok = 1;
                log_success(e);
            } else {
                /* Honest failure signaling: never exit on a read error and
                 * never re-emit stale data. read_ok=0 with an impossible raw
                 * value makes the dropout explicit; cadence is preserved. */
                status = STATUS_READ_FAIL;
                raw = RAW_INVALID;
                read_ok = 0;
                log_failure(e);
            }
            uint64_t ts_us = monotonic_us();
            now_us = ts_us;

            size_t p = 0;
            payload[p++] = 0x80u | 8u;
            p += mp_append_uint(payload + p, 1);
            p += mp_append_uint(payload + p, (uint64_t)stream);
            p += mp_append_uint(payload + p, 2);
            p += mp_append_uint(payload + p, UMI_MESSAGE_TYPE);
            p += mp_append_uint(payload + p, 3);
            p += mp_append_uint(payload + p, e->sequence);
            p += mp_append_uint(payload + p, 4);
            p += mp_append_uint(payload + p, ts_us);
            p += mp_append_uint(payload + p, 100);
            p += mp_append_uint(payload + p, (uint64_t)e->id);
            p += mp_append_uint(payload + p, 101);
            p += mp_append_uint(payload + p, raw);
            p += mp_append_uint(payload + p, 102);
            p += mp_append_uint(payload + p, status);
            p += mp_append_uint(payload + p, 103);
            p += mp_append_uint(payload + p, read_ok);
            e->sequence++;

            uint8_t *frame = batch + batch_len;
            uint32_t payload_size = (uint32_t)p;
            frame[0] = (uint8_t)(UMI_MAGIC);
            frame[1] = (uint8_t)(UMI_MAGIC >> 8);
            frame[2] = (uint8_t)(UMI_MAGIC >> 16);
            frame[3] = (uint8_t)(UMI_MAGIC >> 24);
            frame[4] = (uint8_t)(payload_size);
            frame[5] = (uint8_t)(payload_size >> 8);
            frame[6] = (uint8_t)(payload_size >> 16);
            frame[7] = (uint8_t)(payload_size >> 24);
            memcpy(frame + 8, payload, p);
            batch_len += 8 + p;
        }

        if (duration_us != 0 && now_us - start_us >= duration_us) {
            break;
        }

        if (listen_fd < 0) {
            if (fwrite(batch, 1, batch_len, stdout) != batch_len) {
                break;   /* stdout closed (capture ended): stop cleanly */
            }
            fflush(stdout);
        } else {
            if (client_fd < 0) {
                /* Non-blocking accept: no pending client means this cycle's
                 * frames are dropped (realtime: never buffer stale samples). */
                int c = accept(listen_fd, NULL, NULL);
                if (c >= 0) {
                    /* Bound write latency so a stuck client cannot stall the
                     * loop: a blocked write times out as EAGAIN, a dead client. */
                    struct timeval snd_to;
                    snd_to.tv_sec = 0;
                    snd_to.tv_usec = 200000; /* 200 ms */
                    if (setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &snd_to, sizeof(snd_to)) < 0) {
                        fprintf(stderr, "SO_SNDTIMEO failed, dropping client: %s\n", strerror(errno));
                        close(c);
                    } else {
                        client_fd = c;
                        fprintf(stderr, "client connected\n");
                    }
                } else if (errno != EAGAIN && errno != EWOULDBLOCK) {
                    if ((accept_error_count++ % 100u) == 0u) {
                        fprintf(stderr, "accept failed (count=%llu): %s\n",
                                (unsigned long long)accept_error_count, strerror(errno));
                    }
                }
            }
            if (client_fd >= 0) {
                if (write_all(client_fd, batch, batch_len) != 0) {
                    int saved_errno = errno;
                    close(client_fd);
                    client_fd = -1;
                    fprintf(stderr, "client dropped: %s\n", strerror(saved_errno));
                }
            } else {
                frames_dropped += (uint64_t)count;
            }
        }

        if (status_us != 0 && now_us >= next_status_us) {
            next_status_us += status_us;
            fprintf(stderr, "t=%llus", (unsigned long long)((now_us - start_us) / 1000000u));
            for (int i = 0; i < count; i++) {
                fprintf(stderr, " bus%ld=%llu/%llu", enc[i].bus, (unsigned long long)enc[i].reads,
                        (unsigned long long)enc[i].failures);
            }
            fprintf(stderr, " client=%s dropped=%llu max_gap_ms=%.1f late=%llu skipped=%llu\n",
                    client_fd >= 0 ? "yes" : "no", (unsigned long long)frames_dropped, max_gap_us / 1000.0,
                    (unsigned long long)late_cycles, (unsigned long long)skipped_cycles);
            max_gap_us = 0;
            late_cycles = 0;
            skipped_cycles = 0;
        }

        /* Drift-free pacing: advance the absolute deadline and sleep to it.
         * A signal re-arms to the SAME deadline; a stop request breaks out.
         * A cycle that ended less than a quarter period before its next deadline
         * (the board has one core, and the daemon can lose it for tens of ms)
         * moves the schedule: the next cycle starts a quarter period from now and
         * the deadlines continue from there. Before 2026-11-16 the loop caught
         * up back to back and never slept (55 % of the cycles of mask_ws_01);
         * skipping whole deadlines instead (11-16) cost a third of the samples
         * on the board (68 Hz at nice 0, 92 Hz under SCHED_FIFO, 2026-11-20). With
         * half a period as the margin SCHED_FIFO gave 98.9 Hz; a quarter keeps more.
         * "skipped" in the status line counts these shifts. */
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        next.tv_nsec += period_ns;
        while (next.tv_nsec >= 1000000000L) {
            next.tv_nsec -= 1000000000L;
            next.tv_sec += 1;
        }
        const long long ahead_ns =
            (long long)(next.tv_sec - now.tv_sec) * 1000000000LL + (next.tv_nsec - now.tv_nsec);
        if (ahead_ns < period_ns / 4) {
            skipped_cycles++;
            next = now;
            next.tv_nsec += period_ns / 4;
            while (next.tv_nsec >= 1000000000L) {
                next.tv_nsec -= 1000000000L;
                next.tv_sec += 1;
            }
        }
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL) == EINTR && !g_stop) {
            /* re-arm to the same absolute deadline */
        }
    }

    if (client_fd >= 0) {
        close(client_fd);
    }
    if (listen_fd >= 0) {
        close(listen_fd);
    }
    for (int i = 0; i < count; i++) {
        close(enc[i].fd);
    }
    fflush(stdout);
    return 0;
}
