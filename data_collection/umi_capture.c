// SPDX-License-Identifier: MIT
// Capture native packed MJPEG through V4L2 MMAP. No decoding/transcoding.
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

static volatile sig_atomic_t stopping=0;
static void stop_handler(int sig) { (void)sig; stopping=1; }
static int control(int fd,unsigned long request,void *arg) {
    int rc; do { rc=ioctl(fd,request,arg); } while(rc<0 && errno==EINTR && !stopping); return rc;
}
static int send_bytes(const void *data,size_t size) {
    const unsigned char *p=data;
    while(size && !stopping) {
        ssize_t n=write(STDOUT_FILENO,p,size);
        if(n<0) { if(errno==EINTR) continue; return -1; }
        p+=n; size-=n;
    }
    return size ? -1 : 0;
}
static void u32(unsigned char *p,uint32_t x) { for(int i=0;i<4;i++) p[i]=(unsigned char)(x>>(8*i)); }
static void u64(unsigned char *p,uint64_t x) { for(int i=0;i<8;i++) p[i]=(unsigned char)(x>>(8*i)); }

int main(int argc,char **argv) {
    if(argc!=5) { fprintf(stderr,"usage: umi_capture device width height fps\n"); return 2; }
    int fd=open(argv[1],O_RDWR|O_NONBLOCK);
    if(fd<0) { perror("open UMI camera"); return 1; }
    signal(SIGINT,stop_handler); signal(SIGTERM,stop_handler); signal(SIGPIPE,stop_handler);
    unsigned width=strtoul(argv[2],NULL,10),height=strtoul(argv[3],NULL,10),fps=strtoul(argv[4],NULL,10);
    if(!width || !height || !fps) return 2;
    struct v4l2_capability caps={0};
    if(control(fd,VIDIOC_QUERYCAP,&caps)<0) { perror("QUERYCAP"); return 1; }
    unsigned capability=caps.capabilities & V4L2_CAP_DEVICE_CAPS ? caps.device_caps : caps.capabilities;
    if(!(capability & V4L2_CAP_VIDEO_CAPTURE) || !(capability & V4L2_CAP_STREAMING)) {
        fprintf(stderr,"requires single-planar V4L2 capture with streaming\n"); return 1;
    }
    struct v4l2_format format={0}; format.type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
    format.fmt.pix.width=width; format.fmt.pix.height=height;
    format.fmt.pix.pixelformat=V4L2_PIX_FMT_MJPEG; format.fmt.pix.field=V4L2_FIELD_ANY;
    if(control(fd,VIDIOC_S_FMT,&format)<0) { perror("S_FMT"); return 1; }
    if(format.fmt.pix.width!=width || format.fmt.pix.height!=height || format.fmt.pix.pixelformat!=V4L2_PIX_FMT_MJPEG) {
        fprintf(stderr,"driver changed requested MJPEG mode; refusing capture\n"); return 1;
    }
    struct v4l2_streamparm parameters={0}; parameters.type=format.type;
    parameters.parm.capture.timeperframe.numerator=1; parameters.parm.capture.timeperframe.denominator=fps;
    if(control(fd,VIDIOC_S_PARM,&parameters)<0 || parameters.parm.capture.timeperframe.denominator != fps*parameters.parm.capture.timeperframe.numerator) {
        fprintf(stderr,"driver does not confirm requested frame rate\n"); return 1;
    }
    struct v4l2_requestbuffers request={0}; request.count=8; request.type=format.type; request.memory=V4L2_MEMORY_MMAP;
    if(control(fd,VIDIOC_REQBUFS,&request)<0 || request.count<2 || request.count>64) { perror("REQBUFS"); return 1; }
    void *buffers[64]={0}; size_t lengths[64]={0};
    for(unsigned i=0;i<request.count;i++) {
        struct v4l2_buffer buffer={0}; buffer.type=format.type; buffer.memory=request.memory; buffer.index=i;
        if(control(fd,VIDIOC_QUERYBUF,&buffer)<0) { perror("QUERYBUF"); return 1; }
        lengths[i]=buffer.length; buffers[i]=mmap(NULL,buffer.length,PROT_READ|PROT_WRITE,MAP_SHARED,fd,buffer.m.offset);
        if(buffers[i]==MAP_FAILED || control(fd,VIDIOC_QBUF,&buffer)<0) { perror("map/QBUF"); return 1; }
    }
    enum v4l2_buf_type type=format.type;
    if(control(fd,VIDIOC_STREAMON,&type)<0) { perror("STREAMON"); return 1; }
    int status=0;
    while(!stopping) {
        fd_set fds; FD_ZERO(&fds); FD_SET(fd,&fds); struct timeval wait={.tv_sec=1,.tv_usec=0};
        int ready=select(fd+1,&fds,NULL,NULL,&wait);
        if(ready<0) { if(errno==EINTR) continue; perror("select"); status=1; break; }
        if(!ready) continue;
        struct v4l2_buffer buffer={0}; buffer.type=type; buffer.memory=request.memory;
        if(control(fd,VIDIOC_DQBUF,&buffer)<0) { if(errno==EAGAIN) continue; perror("DQBUF"); status=1; break; }
        struct timespec now; clock_gettime(CLOCK_MONOTONIC,&now);
        if(buffer.index>=request.count || buffer.bytesused>lengths[buffer.index]) { status=1; break; }
        unsigned char header[52]={0}; memcpy(header,"ECHOUVC1",8);
        u64(header+8,(uint64_t)buffer.timestamp.tv_sec*1000000000+(uint64_t)buffer.timestamp.tv_usec*1000);
        u64(header+16,(uint64_t)now.tv_sec*1000000000+now.tv_nsec);
        u32(header+24,buffer.sequence); u32(header+28,buffer.flags); u32(header+32,width); u32(header+36,height);
        u32(header+40,buffer.bytesused); u32(header+44,parameters.parm.capture.timeperframe.numerator);
        u32(header+48,parameters.parm.capture.timeperframe.denominator);
        if(send_bytes(header,sizeof(header))<0 || send_bytes(buffers[buffer.index],buffer.bytesused)<0) { status=stopping ? 0 : 1; break; }
        if(control(fd,VIDIOC_QBUF,&buffer)<0) { perror("QBUF"); status=1; break; }
    }
    control(fd,VIDIOC_STREAMOFF,&type);
    for(unsigned i=0;i<request.count;i++) munmap(buffers[i],lengths[i]);
    close(fd); return status;
}
