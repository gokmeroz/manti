#include <pspkernel.h>
#include <pspdebug.h>
#include <pspctrl.h>
#include <psppower.h>
#include <pspaudio.h>
#include <pspsysmem.h>
#include <pspiofilemgr.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

PSP_MODULE_INFO("MantiBench", PSP_MODULE_USER, 1, 0);
PSP_MAIN_THREAD_ATTR(PSP_THREAD_ATTR_USER | PSP_THREAD_ATTR_VFPU);
PSP_HEAP_SIZE_KB(256);
#define MiB (1024u * 1024u)
#define N 1024
#define REPS 4096
#define SAMPLES 1024
#define RATE 22050
#define TESTFILE "ms0:/PSP/GAME/MantiBench/read-test.bin"
#define print pspDebugScreenPrintf
static float a[N] __attribute__((aligned(16)));
static float b[N] __attribute__((aligned(16)));
static unsigned char buf[128*1024] __attribute__((aligned(64)));
static short pcm[SAMPLES] __attribute__((aligned(64)));
static volatile float sink;

static void wait_cross(void) {
    SceCtrlData pad;
    do { sceCtrlReadBufferPositive(&pad, 1); } while (pad.Buttons & PSP_CTRL_CROSS);
    do { sceCtrlReadBufferPositive(&pad, 1); } while (!(pad.Buttons & PSP_CTRL_CROSS));
}
static void ram_test(void) {
    SceUID ids[256]; int count=0;
    unsigned total=0, lo=0, hi=64*4;
    /* Probe partition 2 (user memory) in 256 KiB units. No kernel access. */
    while (lo<hi) {
        unsigned mid=(lo+hi+1)/2;
        SceUID id=sceKernelAllocPartitionMemory(2,"MantiProbe",PSP_SMEM_Low,mid*(MiB/4),NULL);
        if (id>=0) { sceKernelFreePartitionMemory(id); lo=mid; }
        else hi=mid-1;
    }
    /* Sample the total allocatable space, freeing every block afterward. */
    for (unsigned sz=MiB; sz>=MiB/4; sz/=4) {
        while (count<256) {
            SceUID id=sceKernelAllocPartitionMemory(2,"MantiChunk",PSP_SMEM_Low,sz,NULL);
            if (id<0) break;
            ids[count++]=id; total+=sz;
        }
    }
    while (count) sceKernelFreePartitionMemory(ids[--count]);
    print("User RAM allocatable: >= %.2f MiB\n",(double)total/MiB);
    print("Largest block: >= %.2f MiB\n",lo/4.0);
}
static void storage_test(void) {
    SceUID fd=sceIoOpen(TESTFILE,PSP_O_RDONLY,0);
    if(fd<0){ print("Storage: open failed 0x%08X\n",(unsigned)fd); return; }
    uint64_t bytes=0, start=sceKernelGetSystemTimeWide(); int r;
    while((r=sceIoRead(fd,buf,sizeof(buf)))>0) bytes+=(unsigned)r;
    uint64_t elapsed=sceKernelGetSystemTimeWide()-start;
    sceIoClose(fd);
    if(r<0 || !elapsed || !bytes){print("Storage: read failed/empty\n");return;}
    print("Read: %.2f MB/s (%.1f MiB, %.2f s)\n",(double)bytes/elapsed,(double)bytes/MiB,elapsed/1e6);
}
static __attribute__((noinline,noclone)) float scalar_dot(const float *x,const float *y){
    float s=0;
    for(int i=0;i<N;i+=4) s+=((x[i]*y[i]+x[i+1]*y[i+1])+x[i+2]*y[i+2])+x[i+3]*y[i+3];
    return s;
}
static __attribute__((noinline,noclone)) float vfpu_dot(const float *x,const float *y){
    float sum=0;
    for(int i=0;i<N;i+=4){
        float part;
        __asm__ volatile("lv.q C000, 0(%1)\n\t"
                         "lv.q C010, 0(%2)\n\t"
                         "vdot.q S020, C000, C010\n\t"
                         "sv.s S020, 0(%0)\n\t"
                         : : "r"(&part), "r"(x+i),"r"(y+i) : "memory");
        sum+=part;
    }
    return sum;
}
static double bench(float (*fn)(const float*,const float*)){
    uint64_t start=sceKernelGetSystemTimeWide();
    for(int j=0;j<REPS;j++) { __asm__ volatile("" ::: "memory"); sink=fn(a,b); }
    uint64_t us=sceKernelGetSystemTimeWide()-start;
    return us ? (2.0*N*REPS)/us : 0;
}
static void compute_test(void){
    for(int i=0;i<N;i++){a[i]=(i%13-6)*0.125f; b[i]=(i%17-8)*0.0625f;}
    float ref=scalar_dot(a,b), got=vfpu_dot(a,b);
    double cpu=bench(scalar_dot), vfpu=bench(vfpu_dot);
    print("Scalar: %.2f nominal MFLOPS\n",cpu);
    print("VFPU: %.2f nominal MFLOPS\n",vfpu);
    print("Dot check: %s (%.5f vs %.5f)\n",fabsf(ref-got)<0.001f?"PASS":"FAIL",(double)ref,(double)got);
    if(cpu>0 && fabsf(ref-got)<0.001f) print("Speedup: %.2fx\n",vfpu/cpu);
}
static void mic_capture(const char *label){
    unsigned peak=0, clipped=0; double squares=0; unsigned count=0;
    uint64_t start=sceKernelGetSystemTimeWide();
    for(int frame=0;frame<64;frame++){
        int r=sceAudioInputBlocking(SAMPLES,RATE,pcm);
        if(r<0){print("Mic error 0x%08X\n",(unsigned)r);return;}
        for(int j=0;j<SAMPLES;j++){
            int v=pcm[j]; unsigned absval=(unsigned)(v<0?-v:v);
            if(absval>peak)peak=absval;
            if(absval>=32760)clipped++;
            squares+=(double)v*v; count++;
        }
    }
    uint64_t elapsed=sceKernelGetSystemTimeWide()-start;
    print("%s RMS %.1f, peak %u\n",label,sqrt(squares/count),peak);
    print("Samples %u, clipped %u, %.2f s\n",count,clipped,elapsed/1e6);
}
int main(void){
    pspDebugScreenInit();
    print("MantiBench v0.1 - physical PSP\n");
    print("Firmware: 0x%08X\n",(unsigned)sceKernelDevkitVersion());
    print("CPU: %d MHz; bus: %d MHz\n",scePowerGetCpuClockFrequencyInt(),scePowerGetBusClockFrequencyInt());
    print("RAM probe...\n"); ram_test();
    print("Storage probe...\n"); storage_test();
    print("Compute probe...\n"); compute_test();
    print("Mic: press X, stay silent for 3 s\n"); wait_cross();
    int r=sceAudioInputInit(0,20,0);
    if(r<0) print("Mic init error 0x%08X\n",(unsigned)r);
    else {mic_capture("Quiet"); print("Press X and speak for 3 s\n"); wait_cross(); mic_capture("Voice");}
    print("Done. Photograph results. X to exit.\n"); wait_cross();
    sceKernelExitGame(); return 0;
}
