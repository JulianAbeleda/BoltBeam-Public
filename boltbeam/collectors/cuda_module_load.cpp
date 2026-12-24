// Every module the CUDA driver loads, written as the driver holds it: BOLTBEAM_MODULES/<pid>-<n>.cubin and a row in
// modules.csv. The driver loads this library itself (CUDA_INJECTION64_PATH) at cuInit and calls InitializeInjection.
// Only the CUPTI callback API is used: no counter, event or profiler session is opened. Any failure ends the process.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <cstring>
#include <ctime>
#include <mutex>
#include <map>
#include <pthread.h>

static unsigned count;

static void stop(const char* what, const char* why) { fprintf(stderr, "BOLTBEAM_MODULES failed %s: %s\n", what, why); _exit(91); }

#ifdef BB_ROUTE_ROWS
// A host CHECK already reads each generated plan before restoring the reference.
// Observe that completed transfer only. Never call CUDA from a CUPTI callback.
struct Route { const char *select, *consumer; size_t bytes, pairs; };
static const Route routes[] = { BB_ROUTE_ROWS };
struct Watch { const Route *row; bool consumer; };
struct Pending {
  const Route *row;
  CUcontext context;
  CUstream stream;
  CUdeviceptr output;
  void *host;
  unsigned long long start;
  bool synced;
  pthread_t owner;
};
static Pending pending{};
static std::mutex lock;
static FILE *evidence;
static std::map<CUfunction,Watch> watched;
static unsigned serial;
static void finish() {
  if (pending.row || !serial) stop("routing","missing consumer or no observed launches");
  if (fprintf(evidence,"end %u\n",serial)<0 || fclose(evidence)) stop("routing","incomplete trace");
}
static void CUPTIAPI observe(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void *raw) {
  const auto &d=*static_cast<const CUpti_CallbackData*>(raw);
  if (domain!=CUPTI_CB_DOMAIN_DRIVER_API || d.callbackSite!=CUPTI_API_EXIT) return;
  if (!d.functionReturnValue || *static_cast<const CUresult*>(d.functionReturnValue)!=CUDA_SUCCESS) return;
  std::lock_guard<std::mutex> guard(lock);
  if (id==CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction) {
    const auto &p=*static_cast<const cuModuleGetFunction_params*>(d.functionParams);
    for (auto &r:routes) {
      bool consumer=!strcmp(p.name,r.consumer);
      if (!consumer && strcmp(p.name,r.select)) continue;
      if (!watched.emplace(*p.hfunc,Watch{&r,consumer}).second) stop("routing","ambiguous function");
    }
    return;
  }
  if (id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
    cuLaunchKernelEx_params p; memcpy(&p,d.functionParams,sizeof p);
    auto it=watched.find(p.f);
    if (it==watched.end()) return;
    if (!p.config || !p.kernelParams || !p.kernelParams[0] || p.extra) stop("routing","unsupported launch ABI");
    CUdeviceptr base; memcpy(&base,p.kernelParams[0],sizeof base);
    auto *row=it->second.row;
    if (!base || !d.context) stop("routing","null pointer or missing context");
    if (it->second.consumer) {
      if (row!=pending.row || !pending.synced || pending.context!=d.context || pending.stream!=p.config->hStream ||
          base!=pending.output+2*row->pairs*sizeof(int32_t)) stop("routing","unmatched expert plan");
      pending={};
    } else {
      if (pending.row) stop("routing","overlapping plans");
      timespec ts{}; if (clock_gettime(CLOCK_MONOTONIC,&ts)) stop("routing","missing clock");
      pending={row,d.context,p.config->hStream,base,nullptr,ts.tv_sec*1000000ULL+ts.tv_nsec/1000,false,pthread_self()};
    }
    return;
  }
  if (!pending.row || pending.synced || d.context!=pending.context) return;
  if (id==CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2 || id==CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz) {
    cuMemcpyDtoHAsync_v2_params p; memcpy(&p,d.functionParams,sizeof p);
    if (p.hStream!=pending.stream) return;
    if (!pthread_equal(pending.owner,pthread_self()) || pending.host || !p.dstHost || p.srcDevice!=pending.output || p.ByteCount!=pending.row->bytes)
      stop("routing","ambiguous plan transfer or wrong byte count");
    pending.host=p.dstHost;
  } else if (pending.host && (id==CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize || id==CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz)) {
    cuStreamSynchronize_params p; memcpy(&p,d.functionParams,sizeof p);
    if (p.hStream!=pending.stream) return;
    if (!pthread_equal(pending.owner,pthread_self())) stop("routing","sync on foreign thread");
    const auto &r=*pending.row;
    const auto *ids=static_cast<const int32_t*>(pending.host);
    if (fprintf(evidence,"%u %llu %s %d",serial++,pending.start,r.select,ids[2*r.pairs])<0) stop("routing","write failed");
    for (size_t n=0;n<r.pairs;++n) if (fprintf(evidence," %d",ids[n])<0) stop("routing","ID write failed");
    if (fputc('\n',evidence)==EOF) stop("routing","write failed");
    pending.synced=true;
  }
}
#ifdef BB_ROUTE_TEST
// Feed the real callback synthetic API records. No CUDA calls.
int main(int argc,char** argv) {
  if (argc!=2) return 1;
  evidence=stdout;
  CUpti_CallbackData d{};
  CUresult result=CUDA_SUCCESS;
  d.functionReturnValue=&result;
  d.callbackSite=CUPTI_API_EXIT;
  d.context=reinterpret_cast<CUcontext>(1);
  auto emit=[&](auto code, auto &p) {d.functionParams=&p; observe(nullptr,CUPTI_CB_DOMAIN_DRIVER_API,code,&d);};
  CUfunction select=reinterpret_cast<CUfunction>(1), consumer=reinterpret_cast<CUfunction>(2);
  cuModuleGetFunction_params get{&select,nullptr,routes[0].select};
  emit(CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,get);
  get.hfunc=&consumer; get.name=routes[0].consumer;
  emit(CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,get);
  CUlaunchConfig config{};
  CUdeviceptr base=256;
  void *params[]={&base};
  cuLaunchKernelEx_params launch{&config,select,params,nullptr};
  emit(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,launch);
  int32_t words[9]={1,3,3,2,0,0,0,0,3};
  cuMemcpyDtoHAsync_v2_params copy{words,base,sizeof words,nullptr};
  if (!strcmp(argv[1],"size")) --copy.ByteCount;
  if (!strcmp(argv[1],"address")) ++copy.srcDevice;
  emit(CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2,copy);
  if (!strcmp(argv[1],"twice")) emit(CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2,copy);
  cuStreamSynchronize_params sync{};
  if (strcmp(argv[1],"sync")) emit(CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,sync);
  launch.f=consumer;
  base+=8*4;
  if (!strcmp(argv[1],"view")) ++base;
  emit(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,launch);
  finish();
}
#endif
#endif

static void CUPTIAPI loaded(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* data) {
  if (domain != CUPTI_CB_DOMAIN_RESOURCE || id != CUPTI_CBID_RESOURCE_MODULE_LOADED) return;
  auto* resource = static_cast<const CUpti_ResourceData*>(data);
  auto* module = static_cast<const CUpti_ModuleResourceData*>(resource->resourceDescriptor);
  char path[4096], row[256];
  unsigned n = __sync_fetch_and_add(&count, 1);
  snprintf(path, sizeof path, "%s/%d-%u.cubin", getenv("BOLTBEAM_MODULES"), getpid(), n);
  FILE* f = fopen(path, "wbx");
  if (!f || fwrite(module->pCubin, 1, module->cubinSize, f) != module->cubinSize || fclose(f)) stop("writing", path);
  int length = snprintf(row, sizeof row, "%d-%u.cubin,%zu,%p,%u,%d\n", getpid(), n, module->cubinSize,
                        static_cast<void*>(resource->context), module->moduleId, getpid());
  snprintf(path, sizeof path, "%s/modules.csv", getenv("BOLTBEAM_MODULES"));
  f = fopen(path, "a");  // one write per row: rows of several threads or processes do not interleave
  if (!f || fwrite(row, 1, length, f) != static_cast<size_t>(length) || fclose(f)) stop("writing", path);
}

extern "C" int InitializeInjection(void) {
  CUpti_SubscriberHandle subscriber;
#ifdef BB_ROUTE_ROWS
  auto *path=getenv("BOLTBEAM_ROUTE_OUT");
  auto is=[](const char *key,const char *value) {auto *v=getenv(key); return v && !strcmp(v,value);};
  if (!is("GGML_ARCHIVE_BACKEND","host") || !is("GGML_ARCHIVE_MODE","clean") ||
      !is("GGML_CUDA_EXT_KERNELS_CHECK","1") || !is("GGML_CUDA_EXT_KERNELS_CHECK_VERDICT","1") ||
      !is("GGML_CUDA_DISABLE_GRAPHS","1") || getenv("GGML_CUDA_EXT_KERNELS_CHECK_DEVICE"))
    stop("routing","requires uncaptured clean host CHECK");
  if (!path || !(evidence=fopen(path,"wx")) || atexit(finish)) stop("routing","need a new output path");
  if (cuptiSubscribe(&subscriber,observe,nullptr)!=CUPTI_SUCCESS) stop("routing","CUPTI subscribe");
  for (auto id:{CUPTI_DRIVER_TRACE_CBID_cuModuleGetFunction,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
                CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2,
                CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz,CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
                CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz})
    if (cuptiEnableCallback(1,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,id)!=CUPTI_SUCCESS) stop("routing","enable callback");
  return 1;
#else
  const char* why = "?";
  if (!getenv("BOLTBEAM_MODULES")) stop("starting", "BOLTBEAM_MODULES is not set");
  CUptiResult r = cuptiSubscribe(&subscriber, loaded, nullptr);
  if (r != CUPTI_SUCCESS) { cuptiGetResultString(r, &why); stop("cuptiSubscribe", why); }
  r = cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
  if (r != CUPTI_SUCCESS) { cuptiGetResultString(r, &why); stop("cuptiEnableCallback", why); }
  fprintf(stderr, "BOLTBEAM_MODULES subscribed pid=%d\n", getpid());
  return 1;
#endif
}
