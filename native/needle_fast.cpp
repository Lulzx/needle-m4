#include "needle_fast.h"

#include "cactus_kernels.h"
#include "cq_preexpand.h"
#include "threading.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t TAG = 0x05E12A83;
constexpr size_t HDR = 120, REC = 44;
constexpr int D = 512, LANES = 4, HEADS = 8, KVH = 4, HD = 64;
constexpr int LAYERS = 27, VOCAB = 8192, CACHE = 256;

uint32_t r32(const uint8_t* p) { uint32_t v; std::memcpy(&v,p,4); return v; }
uint64_t r64(const uint8_t* p) { uint64_t v; std::memcpy(&v,p,8); return v; }
float rf32(const uint8_t* p) { float v; std::memcpy(&v,p,4); return v; }
float sigmoid(float x) { return 1.0f/(1.0f+std::exp(-x)); }

struct Rec { uint8_t type; std::vector<uint32_t> shape; const uint8_t* data; size_t bytes; uint32_t group,bits; };

struct Q {
    CactusQuantMatrix base{};
    std::unique_ptr<NeedleExpandedCQ> fast;
    CactusQuantMatrix& m() { return fast->matrix; }
};

struct FusedQ {
    CactusQuantMatrix matrix{};
    std::vector<int8_t> weights;
    std::vector<float> norms;
};

struct Model {
    std::vector<uint8_t> blob;
    std::vector<Rec> rec;
    std::array<std::vector<__fp16>,3> cb;
    std::vector<Q> quant;
    std::array<FusedQ,LAYERS> mhc;
    std::array<FusedQ,LAYERS> qkvg;
    std::array<std::vector<float>,LANES> state;
    std::array<std::vector<float>,LANES> next_state;
    std::array<std::vector<int8_t>,LAYERS> kc,vc;
    std::array<std::vector<float>,LAYERS> ks,vs;
    std::vector<uint32_t> history;
    std::array<std::array<std::vector<__fp16>,10>,2> engram_raw;
    std::vector<float> flat,nx,u,block,of,y,z,x,score;
    std::vector<__fp16> nxh,routes,hidden,qkvg_out,q,k,v,g,o,att,on,yn,xn,logits;
    std::string error;
    int pos=0;
    double profile_qkvg=0,profile_attention=0,profile_out=0,profile_lm=0,profile_step=0;
    uint64_t profile_steps=0;
    bool profile_enabled=std::getenv("NEEDLE_PROFILE")!=nullptr;

    explicit Model(const char* path) {
        std::ifstream f(path,std::ios::binary|std::ios::ate); if(!f) throw std::runtime_error("open cact failed");
        auto n=f.tellg(); f.seekg(0); blob.resize(size_t(n)); f.read((char*)blob.data(),n);
        if(blob.size()<HDR || r32(blob.data())!=TAG) throw std::runtime_error("bad cact");
        uint32_t nt=r32(blob.data()+4), nc=r32(blob.data()+8);
        size_t co=HDR; const int lens[3]={4,8,16};
        for(int b=0;b<3;b++){ cb[b].resize(lens[b]); for(int i=0;i<lens[b];i++) cb[b][i]=(__fp16)rf32(blob.data()+co+4*i); co+=4*lens[b]; }
        const uint8_t* rp=blob.data()+HDR+4*nc;
        rec.reserve(nt); quant.resize(nt);
        for(uint32_t i=0;i<nt;i++,rp+=REC){
            Rec x{rp[0],{},nullptr,size_t(r64(rp+28)),r32(rp+36),r32(rp+40)};
            for(int j=0;j<rp[1];j++) x.shape.push_back(r32(rp+4+4*j));
            size_t off=size_t(r64(rp+20)); if(off+x.bytes>blob.size()) throw std::runtime_error("bad tensor"); x.data=blob.data()+off; rec.push_back(x);
        }
        for(size_t i=0;i<rec.size();i++) if(rec[i].type==3) make_q(i);
        for(int layer=0;layer<LAYERS;layer++){ make_mhc(layer); make_qkvg(layer); }
        for(auto& x:state)x.assign(D,0);for(auto& x:next_state)x.assign(D,0); for(auto& x:kc)x.assign(2*CACHE*KVH*HD,0); for(auto& x:vc)x.assign(2*CACHE*KVH*HD,0);for(auto& x:ks)x.assign(2*CACHE*KVH*(HD/32),0);for(auto& x:vs)x.assign(2*CACHE*KVH*(HD/32),0);
        for(auto& site:engram_raw) for(auto& tap:site) tap.assign(D,0);
        flat.reserve(LANES*D);nx.reserve(LANES*D);nxh.reserve(LANES*D);routes.reserve(24);
        for(auto*p:{&u,&block,&of,&y,&z,&x})p->reserve(D);
        for(auto*p:{&hidden,&q,&k,&v,&g,&o,&att,&on,&yn,&xn})p->reserve(D);
        logits.reserve(VOCAB);
    }
    ~Model(){if(std::getenv("NEEDLE_PROFILE")&&profile_steps){double z=1e6/profile_steps;std::cerr<<"needle profile us/token: qkvg="<<profile_qkvg*z<<" attention="<<profile_attention*z<<" out="<<profile_out*z<<" lm="<<profile_lm*z<<" other="<<(profile_step-profile_qkvg-profile_attention-profile_out-profile_lm)*z<<" total="<<profile_step*z<<"\n";}}

    void make_q(size_t i){ auto&r=rec[i]; uint32_t N=r.shape[0],K=r.shape[1]; size_t pb=size_t(N)*K*r.bits/8;
        int ci=r.bits==2?0:r.bits==3?1:2; Q&q=quant[i]; q.base={r.bits,K,N,r.group,K/r.group,0,cb[ci].data(),nullptr,nullptr,
            (const __fp16*)(r.data+pb),r.data,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
        q.fast=std::make_unique<NeedleExpandedCQ>(q.base);
    }
    const __fp16* fp(size_t i) const { return (const __fp16*)rec[i].data; }
    CactusQuantMatrix sub(size_t i,uint32_t row,uint32_t n){ auto m=quant[i].m(); size_t rb=size_t(m.K)*m.bits/8;
        m.N=n; m.packed_indices+=size_t(row)*rb; m.norms+=size_t(row)*m.num_groups;
        m.expanded+=size_t(row)*m.num_groups*m.group_size; m.norm_f32+=size_t(row)*m.num_groups; return m; }
    void make_mhc(int layer){
        auto pre=sub(385,layer*4,4),post=sub(386,layer*4,4),res=sub(387,layer*16,16);
        auto&f=mhc[layer];f.matrix=pre;f.matrix.N=24;f.weights.reserve(size_t(24)*pre.K);f.norms.reserve(size_t(24)*pre.num_groups);
        for(auto*m:{&pre,&post,&res}){size_t rows=m->N;f.weights.insert(f.weights.end(),m->expanded,m->expanded+rows*m->K);f.norms.insert(f.norms.end(),m->norm_f32,m->norm_f32+rows*m->num_groups);}
        f.matrix.expanded=f.weights.data();f.matrix.norm_f32=f.norms.data();
    }
    void make_qkvg(int layer){
        const size_t b=1+layer*14;
        auto q=sub(b+1,0,HEADS*HD),k=sub(b+2,0,KVH*HD),v=sub(b+3,0,KVH*HD),g=sub(b+6,0,HEADS*HD);
        auto&f=qkvg[layer];f.matrix=q;f.matrix.N=2*HEADS*HD+2*KVH*HD;
        f.weights.reserve(size_t(f.matrix.N)*q.K);f.norms.reserve(size_t(f.matrix.N)*q.num_groups);
        for(auto*m:{&q,&k,&v,&g}){size_t rows=m->N;f.weights.insert(f.weights.end(),m->expanded,m->expanded+rows*m->K);f.norms.insert(f.norms.end(),m->norm_f32,m->norm_f32+rows*m->num_groups);}
        f.matrix.expanded=f.weights.data();f.matrix.norm_f32=f.norms.data();
    }
    void qmm(CactusQuantMatrix&m,const std::vector<__fp16>&x,std::vector<__fp16>&y){ y.resize(m.N); cactus_quant_matmul(&m,x.data(),1,y.data()); }
    void qmm_batch(CactusQuantMatrix&m,const std::vector<__fp16>&x,size_t rows,std::vector<__fp16>&y){y.resize(rows*m.N);cactus_quant_matmul(&m,x.data(),rows,y.data());}

    static void rms_row(const float*src,__fp16*dst,const __fp16*w,size_t n=D){float s=0;for(size_t i=0;i<n;i++)s+=src[i]*src[i];float z=1/std::sqrt(s/n+1e-6f);for(size_t i=0;i<n;i++)dst[i]=(__fp16)(src[i]*z*(1+float(w[i])));}
    static void unit_row(const float*src,float*dst,size_t n){float s=0;for(size_t i=0;i<n;i++)s+=src[i]*src[i];float z=1/std::sqrt(s/n+1e-6f);for(size_t i=0;i<n;i++)dst[i]=src[i]*z;}
    int select_logits(const uint32_t*allowed,size_t allowed_count){if(allowed&&allowed_count){uint32_t best=allowed[0];if(best>=logits.size())throw std::runtime_error("allowed token out of range");for(size_t i=1;i<allowed_count;i++){uint32_t candidate=allowed[i];if(candidate>=logits.size())throw std::runtime_error("allowed token out of range");if(logits[candidate]>logits[best])best=candidate;}return int(best);}return int(std::max_element(logits.begin(),logits.end())-logits.begin());}
    static void prefill_attention(const std::vector<__fp16>&queries,const std::vector<__fp16>&keys,const std::vector<__fp16>&values,std::vector<__fp16>&output,size_t length){
        output.resize(length*HEADS*HD);auto work=[&](size_t begin,size_t end){for(size_t h=begin;h<end;h++){size_t kh=h/(HEADS/KVH);std::vector<float>qf(length*HD),kf(length*HD),vf(length*HD),scores(length*length),head_out(length*HD);for(size_t t=0;t<length;t++)for(int d=0;d<HD;d++){qf[t*HD+d]=float(queries[t*HEADS*HD+h*HD+d]);kf[t*HD+d]=float(keys[t*KVH*HD+kh*HD+d]);vf[t*HD+d]=float(values[t*KVH*HD+kh*HD+d]);}cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,int(length),int(length),HD,1.0f/8.0f,qf.data(),HD,kf.data(),HD,0.0f,scores.data(),int(length));for(size_t row=0;row<length;row++){size_t first=row+1>CACHE?row+1-CACHE:0;float mx=-1e30f;for(size_t col=first;col<=row;col++)mx=std::max(mx,scores[row*length+col]);float sum=0;for(size_t col=0;col<first;col++)scores[row*length+col]=0;for(size_t col=first;col<=row;col++){float value=std::exp(scores[row*length+col]-mx);scores[row*length+col]=value;sum+=value;}for(size_t col=row+1;col<length;col++)scores[row*length+col]=0;float inv=1/sum;for(size_t col=first;col<=row;col++)scores[row*length+col]*=inv;}cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,int(length),HD,int(length),1.0f,scores.data(),int(length),vf.data(),HD,0.0f,head_out.data(),HD);for(size_t t=0;t<length;t++)for(int d=0;d<HD;d++)output[t*HEADS*HD+h*HD+d]=(__fp16)head_out[t*HD+d];}};CactusThreading::get_spin_gemv_pool().run(HEADS,work);
    }

    static void rms(const std::vector<float>&x,std::vector<__fp16>&y,const __fp16*w){ float s=0;for(float v:x)s+=v*v; float z=1/std::sqrt(s/x.size()+1e-6f);y.resize(x.size());for(size_t i=0;i<x.size();i++)y[i]=(__fp16)(x[i]*z*(1+float(w[i]))); }
    static void unit(const std::vector<float>&x,std::vector<float>&y){ float s=0;for(float v:x)s+=v*v;float z=1/std::sqrt(s/x.size()+1e-6f);y.resize(x.size());for(size_t i=0;i<x.size();i++)y[i]=x[i]*z; }
    static void fwht(std::vector<float>&x){ for(int h=1;h<D;h*=2)for(int i=0;i<D;i+=2*h)for(int j=i;j<i+h;j++){float a=x[j],b=x[j+h];x[j]=a+b;x[j+h]=a-b;} float z=1/std::sqrt(float(D));for(float&v:x)v*=z; }
    static void sinkhorn(float*a){ static const int iterations=[](){const char*e=std::getenv("NEEDLE_SINKHORN_ITERS");return e?std::max(1,std::atoi(e)):20;}();for(int it=0;it<iterations;it++){for(int i=0;i<4;i++){float mx=-1e30f;for(int j=0;j<4;j++)mx=std::max(mx,a[i*4+j]);float s=0;for(int j=0;j<4;j++)s+=std::exp(a[i*4+j]-mx);float l=mx+std::log(s);for(int j=0;j<4;j++)a[i*4+j]-=l;}for(int j=0;j<4;j++){float mx=-1e30f;for(int i=0;i<4;i++)mx=std::max(mx,a[i*4+j]);float s=0;for(int i=0;i<4;i++)s+=std::exp(a[i*4+j]-mx);float l=mx+std::log(s);for(int i=0;i<4;i++)a[i*4+j]-=l;}}for(int i=0;i<16;i++)a[i]=std::exp(a[i]); }

    void embedding(uint32_t token,std::vector<__fp16>&out){auto&m=quant[0].m();out.resize(D);cactus_quant_dequantize_hadamard_embedding_row(m.bits,m.K,m.group_size,m.num_groups,token,m.packed_indices,m.codebook,m.norms,nullptr,nullptr,nullptr,nullptr,out.data());float z=std::sqrt(float(D));for(auto&v:out)v=(__fp16)(float(v)*z);}

    void engram(uint32_t token,std::array<std::vector<__fp16>,2>&ek,std::array<std::vector<__fp16>,2>&ev){ history.push_back(token);if(history.size()>16)history.erase(history.begin());
        uint32_t orders[2]={2,3}; for(int site=0;site<2;site++){std::vector<__fp16> enc;enc.reserve(D);auto&tm=quant[388+4*site].m();for(int oi=0;oi<2;oi++)for(int head=0;head<2;head++){uint32_t seed=0x9E3779B9u*(oi*2+head+1),acc=seed;for(uint32_t j=0;j<orders[oi];j++){uint32_t u=history.size()>j?history[history.size()-1-j]:0;acc=(acc^u)*0x01000193u;}acc^=acc>>15;uint32_t row=(oi*2+head)*8192+(acc%8192);std::vector<__fp16> part(128);cactus_quant_dequantize_hadamard_embedding_row(tm.bits,tm.K,tm.group_size,tm.num_groups,row,tm.packed_indices,tm.codebook,tm.norms,nullptr,nullptr,nullptr,nullptr,part.data());enc.insert(enc.end(),part.begin(),part.end());}
            auto km=quant[389+4*site].m(),vm=quant[390+4*site].m();qmm(km,enc,ek[site]);std::vector<__fp16>raw;qmm(vm,enc,raw);for(int j=9;j>0;j--)engram_raw[site][j]=engram_raw[site][j-1];engram_raw[site][0]=raw;ev[site].assign(D,0);const __fp16*t=fp(391+4*site);for(int j=0;j<4;j++)for(int d=0;d<D;d++)ev[site][d]=(__fp16)(float(ev[site][d])+float(t[j*D+d])*float(engram_raw[site][j*3][d]));}}

    int step(uint32_t token,const uint32_t*allowed=nullptr,size_t allowed_count=0){std::chrono::steady_clock::time_point profile_begin,profile_at;if(profile_enabled)profile_begin=std::chrono::steady_clock::now(); std::vector<__fp16>emb;embedding(token,emb);for(int l=0;l<LANES;l++)for(int d=0;d<D;d++)state[l][d]=float(emb[d]);
        std::array<std::vector<__fp16>,2>ek,ev;engram(token,ek,ev);
        float rope_c[HD/2],rope_s[HD/2];for(int d=0;d<HD/2;d++){float ang=pos*std::pow(100000.0f,-2.0f*d/HD);rope_c[d]=std::cos(ang);rope_s[d]=std::sin(ang);}
        for(int layer=0;layer<LAYERS;layer++){
            flat.resize(LANES*D);for(int l=0;l<LANES;l++)for(int d=0;d<D;d++)flat[l*D+d]=state[l][d];unit(flat,nx);
            nxh.resize(nx.size());for(size_t i=0;i<nx.size();i++)nxh[i]=(__fp16)nx[i];qmm(mhc[layer].matrix,nxh,routes);const __fp16*rp=routes.data(),*ro=routes.data()+4,*rr=routes.data()+8;
            const float ap=float(fp(379)[layer]),ao=float(fp(380)[layer]);const float ar=float(fp(381)[layer]);const __fp16*bp=fp(382)+layer*4,*bo=fp(383)+layer*4,*br=fp(384)+layer*16;
            float hp[4],hpo[4];for(int l=0;l<4;l++){float off=(layer%4==l)?4:-4;hp[l]=sigmoid(ap*float(rp[l])+float(bp[l])+off);hpo[l]=2*sigmoid(ao*float(ro[l])+float(bo[l])+((layer%4==l)?0:-4));}
            u.assign(D,0);for(int d=0;d<D;d++)for(int l=0;l<4;l++)u[d]+=hp[l]*state[l][d];for(float& value:u)value=float((__fp16)value);block=u;
            int site=layer==2?0:layer==15?1:-1;if(site>=0){std::vector<float>uf(D),kf(D);unit(u,uf);std::vector<float>ktf(D);for(int d=0;d<D;d++)ktf[d]=float(ek[site][d]);unit(ktf,kf);float dot=0;for(int d=0;d<D;d++)dot+=uf[d]*kf[d];float a=sigmoid(dot/std::sqrt(float(D)));for(int d=0;d<D;d++)block[d]+=a*float(ev[site][d]);}
            size_t b=1+layer*14;rms(block,hidden,fp(b));if(profile_enabled)profile_at=std::chrono::steady_clock::now();qmm(qkvg[layer].matrix,hidden,qkvg_out);if(profile_enabled)profile_qkvg+=std::chrono::duration<double>(std::chrono::steady_clock::now()-profile_at).count();q.assign(qkvg_out.begin(),qkvg_out.begin()+HEADS*HD);k.assign(qkvg_out.begin()+HEADS*HD,qkvg_out.begin()+HEADS*HD+KVH*HD);v.assign(qkvg_out.begin()+HEADS*HD+KVH*HD,qkvg_out.begin()+HEADS*HD+2*KVH*HD);g.assign(qkvg_out.begin()+HEADS*HD+2*KVH*HD,qkvg_out.end());
            auto norm_heads=[&](std::vector<__fp16>&z,const __fp16*w,int nh){for(int h=0;h<nh;h++){float s=0;for(int d=0;d<HD;d++){float a=float(z[h*HD+d]);s+=a*a;}float sc=1/std::sqrt(s/HD+1e-6f);for(int d=0;d<HD;d++)z[h*HD+d]=(__fp16)(float(z[h*HD+d])*sc*(1+float(w[d])));}};norm_heads(q,fp(b+4),HEADS);norm_heads(k,fp(b+5),KVH);
            for(int h=0;h<HEADS;h++)for(int d=0;d<HD/2;d++){float c=rope_c[d],s=rope_s[d];int a=h*HD+d,z=a+HD/2;float x=float(q[a]),y=float(q[z]);q[a]=(__fp16)(x*c-y*s);q[z]=(__fp16)(y*c+x*s);}for(int h=0;h<KVH;h++)for(int d=0;d<HD/2;d++){float c=rope_c[d],s=rope_s[d];int a=h*HD+d,z=a+HD/2;float x=float(k[a]),y=float(k[z]);k[a]=(__fp16)(x*c-y*s);k[z]=(__fp16)(y*c+x*s);}
            int cp=pos%CACHE,cache_len=std::min(pos,CACHE-1),start=pos<CACHE?0:(cp+1)%CACHE;const size_t kv_stride=KVH*HD,scale_stride=KVH*(HD/32);att.resize(D);if(profile_enabled)profile_at=std::chrono::steady_clock::now();cactus_attention_hybrid_int8_fp16(q.data(),kc[layer].data()+start*kv_stride,vc[layer].data()+start*kv_stride,ks[layer].data()+start*scale_stride,vs[layer].data()+start*scale_stride,k.data(),v.data(),att.data(),1,1,cache_len,1,HEADS,KVH,HD,1.0f/8.0f,pos,true,CACHE,32,HD);cactus_quantize_kv_fp16_to_int8(k.data(),kc[layer].data()+cp*kv_stride,ks[layer].data()+cp*scale_stride,1,KVH,HD,32);cactus_quantize_kv_fp16_to_int8(v.data(),vc[layer].data()+cp*kv_stride,vs[layer].data()+cp*scale_stride,1,KVH,HD,32);std::memcpy(kc[layer].data()+(cp+CACHE)*kv_stride,kc[layer].data()+cp*kv_stride,kv_stride);std::memcpy(vc[layer].data()+(cp+CACHE)*kv_stride,vc[layer].data()+cp*kv_stride,kv_stride);std::memcpy(ks[layer].data()+(cp+CACHE)*scale_stride,ks[layer].data()+cp*scale_stride,scale_stride*sizeof(float));std::memcpy(vs[layer].data()+(cp+CACHE)*scale_stride,vs[layer].data()+cp*scale_stride,scale_stride*sizeof(float));for(int d=0;d<D;d++)att[d]=(__fp16)(float(att[d])*sigmoid(float(g[d])));if(profile_enabled)profile_attention+=std::chrono::duration<double>(std::chrono::steady_clock::now()-profile_at).count();
            auto om=quant[b+7].m();if(profile_enabled)profile_at=std::chrono::steady_clock::now();qmm(om,att,o);if(profile_enabled)profile_out+=std::chrono::duration<double>(std::chrono::steady_clock::now()-profile_at).count();of.resize(D);for(int d=0;d<D;d++)of[d]=float(o[d]);rms(of,on,fp(b+8));y.resize(D);float ag=sigmoid(float(fp(b+9)[0]));for(int d=0;d<D;d++)y[d]=block[d]+ag*float(on[d]);rms(y,yn,fp(b+10));z.resize(D);for(int d=0;d<D;d++)z[d]=float(fp(b+11)[d])*float(yn[d]);fwht(z);for(int d=0;d<D;d++){float a=float(fp(b+12)[d])*z[d];z[d]=a*sigmoid(a);}fwht(z);for(int d=0;d<D;d++)y[d]+=float(fp(b+13)[d])*z[d];
            float hs[16];for(int i=0;i<16;i++)hs[i]=ar*float(rr[i])+float(br[i]);sinkhorn(hs);for(int l=0;l<4;l++)for(int d=0;d<D;d++){float mix=0;for(int j=0;j<4;j++)mix+=hs[l*4+j]*state[j][d];next_state[l][d]=float((__fp16)(mix+hpo[l]*(y[d]-u[d])));}state.swap(next_state);
        }
        x.assign(D,0);for(int d=0;d<D;d++)for(int l=0;l<4;l++)x[d]+=state[l][d]/4;rms(x,xn,fp(396));auto em=quant[0].m();if(profile_enabled)profile_at=std::chrono::steady_clock::now();qmm(em,xn,logits);if(profile_enabled){profile_lm+=std::chrono::duration<double>(std::chrono::steady_clock::now()-profile_at).count();profile_step+=std::chrono::duration<double>(std::chrono::steady_clock::now()-profile_begin).count();profile_steps++;}pos++;return select_logits(allowed,allowed_count);
    }

    int prefill(const uint32_t*tokens,size_t count,const uint32_t*allowed,size_t allowed_count){
        if(!tokens||count==0)throw std::runtime_error("empty prefill");reset();bool pp=std::getenv("NEEDLE_PROFILE_PREFILL")!=nullptr;auto pstart=std::chrono::steady_clock::now(),pt=pstart;double peng=0,pmhc=0,pq=0,patt=0,pout=0;
        std::array<std::vector<float>,LANES> states,next_states;for(auto&v:states)v.resize(count*D);for(auto&v:next_states)v.resize(count*D);
        std::array<std::vector<__fp16>,2> eks,evs;for(int site=0;site<2;site++){eks[site].resize(count*D);evs[site].resize(count*D);}
        for(size_t t=0;t<count;t++){std::vector<__fp16>emb;embedding(tokens[t],emb);for(int l=0;l<LANES;l++)for(int d=0;d<D;d++)states[l][t*D+d]=float(emb[d]);std::array<std::vector<__fp16>,2>ek,ev;engram(tokens[t],ek,ev);for(int site=0;site<2;site++){std::memcpy(eks[site].data()+t*D,ek[site].data(),D*sizeof(__fp16));std::memcpy(evs[site].data()+t*D,ev[site].data(),D*sizeof(__fp16));}}if(pp){auto pn=std::chrono::steady_clock::now();peng+=std::chrono::duration<double>(pn-pt).count();pt=pn;}

        std::vector<float> batch_flat(count*LANES*D),batch_nx(count*LANES*D),batch_u(count*D),batch_block(count*D),batch_of(count*D),batch_y(count*D),batch_z(count*D);
        std::vector<__fp16> batch_nxh(count*LANES*D),batch_routes,batch_hidden(count*D),batch_projected,batch_q(count*HEADS*HD),batch_k(count*KVH*HD),batch_v(count*KVH*HD),batch_g(count*HEADS*HD),batch_att(count*D),batch_o,batch_on(count*D),batch_yn(count*D);
        std::vector<float> hpost(count*LANES),route_res(count*LANES*LANES);
        for(int layer=0;layer<LAYERS;layer++){
            for(size_t t=0;t<count;t++){float*fr=batch_flat.data()+t*LANES*D;for(int l=0;l<LANES;l++)for(int d=0;d<D;d++)fr[l*D+d]=states[l][t*D+d];unit_row(fr,batch_nx.data()+t*LANES*D,LANES*D);for(int i=0;i<LANES*D;i++)batch_nxh[t*LANES*D+i]=(__fp16)batch_nx[t*LANES*D+i];}
            qmm_batch(mhc[layer].matrix,batch_nxh,count,batch_routes);
            if(pp){auto pn=std::chrono::steady_clock::now();pmhc+=std::chrono::duration<double>(pn-pt).count();pt=pn;}
            const float ap=float(fp(379)[layer]),ao=float(fp(380)[layer]),ar=float(fp(381)[layer]);const __fp16*bp=fp(382)+layer*4,*bo=fp(383)+layer*4,*br=fp(384)+layer*16;
            int site=layer==2?0:layer==15?1:-1;
            for(size_t t=0;t<count;t++){const __fp16*rp=batch_routes.data()+t*24,*ro=rp+4,*rr=rp+8;float hp[LANES];for(int l=0;l<LANES;l++){float off=(layer%4==l)?4:-4;hp[l]=sigmoid(ap*float(rp[l])+float(bp[l])+off);hpost[t*LANES+l]=2*sigmoid(ao*float(ro[l])+float(bo[l])+((layer%4==l)?0:-4));}float*ur=batch_u.data()+t*D,*blockr=batch_block.data()+t*D;for(int d=0;d<D;d++){float value=0;for(int l=0;l<LANES;l++)value+=hp[l]*states[l][t*D+d];ur[d]=float((__fp16)value);blockr[d]=ur[d];}if(site>=0){float uf[D],kf[D];unit_row(ur,uf,D);float ekf[D];for(int d=0;d<D;d++)ekf[d]=float(eks[site][t*D+d]);unit_row(ekf,kf,D);float dot=0;for(int d=0;d<D;d++)dot+=uf[d]*kf[d];float alpha=sigmoid(dot/std::sqrt(float(D)));for(int d=0;d<D;d++)blockr[d]+=alpha*float(evs[site][t*D+d]);}for(int i=0;i<LANES*LANES;i++)route_res[t*LANES*LANES+i]=ar*float(rr[i])+float(br[i]);}
            size_t b=1+layer*14;for(size_t t=0;t<count;t++)rms_row(batch_block.data()+t*D,batch_hidden.data()+t*D,fp(b));qmm_batch(qkvg[layer].matrix,batch_hidden,count,batch_projected);
            if(pp){auto pn=std::chrono::steady_clock::now();pq+=std::chrono::duration<double>(pn-pt).count();pt=pn;}
            for(size_t t=0;t<count;t++){const __fp16*src=batch_projected.data()+t*(2*HEADS*HD+2*KVH*HD);std::memcpy(batch_q.data()+t*HEADS*HD,src,HEADS*HD*sizeof(__fp16));src+=HEADS*HD;std::memcpy(batch_k.data()+t*KVH*HD,src,KVH*HD*sizeof(__fp16));src+=KVH*HD;std::memcpy(batch_v.data()+t*KVH*HD,src,KVH*HD*sizeof(__fp16));src+=KVH*HD;std::memcpy(batch_g.data()+t*HEADS*HD,src,HEADS*HD*sizeof(__fp16));auto norm_heads=[&](std::vector<__fp16>&values,size_t stride,const __fp16*w,int nh){__fp16*row=values.data()+t*stride;for(int h=0;h<nh;h++){float s=0;for(int d=0;d<HD;d++){float a=float(row[h*HD+d]);s+=a*a;}float sc=1/std::sqrt(s/HD+1e-6f);for(int d=0;d<HD;d++)row[h*HD+d]=(__fp16)(float(row[h*HD+d])*sc*(1+float(w[d])));}};norm_heads(batch_q,HEADS*HD,fp(b+4),HEADS);norm_heads(batch_k,KVH*HD,fp(b+5),KVH);float rope_c[HD/2],rope_s[HD/2];for(int d=0;d<HD/2;d++){float ang=float(t)*std::pow(100000.0f,-2.0f*d/HD);rope_c[d]=std::cos(ang);rope_s[d]=std::sin(ang);}for(int h=0;h<HEADS;h++)for(int d=0;d<HD/2;d++){int a=t*HEADS*HD+h*HD+d,z=a+HD/2;float q0=float(batch_q[a]),q1=float(batch_q[z]);batch_q[a]=(__fp16)(q0*rope_c[d]-q1*rope_s[d]);batch_q[z]=(__fp16)(q1*rope_c[d]+q0*rope_s[d]);}for(int h=0;h<KVH;h++)for(int d=0;d<HD/2;d++){int a=t*KVH*HD+h*HD+d,z=a+HD/2;float k0=float(batch_k[a]),k1=float(batch_k[z]);batch_k[a]=(__fp16)(k0*rope_c[d]-k1*rope_s[d]);batch_k[z]=(__fp16)(k1*rope_c[d]+k0*rope_s[d]);}}
            prefill_attention(batch_q,batch_k,batch_v,batch_att,count);for(size_t i=0;i<count*D;i++)batch_att[i]=(__fp16)(float(batch_att[i])*sigmoid(float(batch_g[i])));
            if(pp){auto pn=std::chrono::steady_clock::now();patt+=std::chrono::duration<double>(pn-pt).count();pt=pn;}
            qmm_batch(quant[b+7].m(),batch_att,count,batch_o);
            if(pp){auto pn=std::chrono::steady_clock::now();pout+=std::chrono::duration<double>(pn-pt).count();pt=pn;}
            for(size_t t=0;t<count;t++){float*ofr=batch_of.data()+t*D,*yr=batch_y.data()+t*D,*zr=batch_z.data()+t*D;for(int d=0;d<D;d++)ofr[d]=float(batch_o[t*D+d]);rms_row(ofr,batch_on.data()+t*D,fp(b+8));float ag=sigmoid(float(fp(b+9)[0]));for(int d=0;d<D;d++)yr[d]=batch_block[t*D+d]+ag*float(batch_on[t*D+d]);rms_row(yr,batch_yn.data()+t*D,fp(b+10));for(int d=0;d<D;d++)zr[d]=float(fp(b+11)[d])*float(batch_yn[t*D+d]);std::vector<float>zt(zr,zr+D);fwht(zt);for(int d=0;d<D;d++){float a=float(fp(b+12)[d])*zt[d];zt[d]=a*sigmoid(a);}fwht(zt);for(int d=0;d<D;d++)yr[d]+=float(fp(b+13)[d])*zt[d];float*hs=route_res.data()+t*LANES*LANES;sinkhorn(hs);for(int l=0;l<LANES;l++)for(int d=0;d<D;d++){float mix=0;for(int j=0;j<LANES;j++)mix+=hs[l*LANES+j]*states[j][t*D+d];next_states[l][t*D+d]=float((__fp16)(mix+hpost[t*LANES+l]*(yr[d]-batch_u[t*D+d])));}}
            states.swap(next_states);
            const size_t first=count>CACHE?count-CACHE:0,kv_stride=KVH*HD,scale_stride=KVH*(HD/32);for(size_t t=first;t<count;t++){size_t cp=t%CACHE;const __fp16*kr=batch_k.data()+t*kv_stride,*vr=batch_v.data()+t*kv_stride;cactus_quantize_kv_fp16_to_int8(kr,kc[layer].data()+cp*kv_stride,ks[layer].data()+cp*scale_stride,1,KVH,HD,32);cactus_quantize_kv_fp16_to_int8(vr,vc[layer].data()+cp*kv_stride,vs[layer].data()+cp*scale_stride,1,KVH,HD,32);std::memcpy(kc[layer].data()+(cp+CACHE)*kv_stride,kc[layer].data()+cp*kv_stride,kv_stride);std::memcpy(vc[layer].data()+(cp+CACHE)*kv_stride,vc[layer].data()+cp*kv_stride,kv_stride);std::memcpy(ks[layer].data()+(cp+CACHE)*scale_stride,ks[layer].data()+cp*scale_stride,scale_stride*sizeof(float));std::memcpy(vs[layer].data()+(cp+CACHE)*scale_stride,vs[layer].data()+cp*scale_stride,scale_stride*sizeof(float));}
        }
        size_t last=count-1;x.assign(D,0);for(int d=0;d<D;d++)for(int l=0;l<LANES;l++)x[d]+=states[l][last*D+d]/LANES;rms(x,xn,fp(396));qmm(quant[0].m(),xn,logits);for(int l=0;l<LANES;l++)for(int d=0;d<D;d++)state[l][d]=states[l][last*D+d];pos=int(count);if(pp){double total=std::chrono::duration<double>(std::chrono::steady_clock::now()-pstart).count(),known=peng+pmhc+pq+patt+pout;std::cerr<<"prefill ms: engram="<<peng*1e3<<" mhc="<<pmhc*1e3<<" qkvg="<<pq*1e3<<" attention="<<patt*1e3<<" out="<<pout*1e3<<" other="<<(total-known)*1e3<<" total="<<total*1e3<<"\n";}return select_logits(allowed,allowed_count);
    }
    void reset(){pos=0;history.clear();for(auto&x:kc)std::fill(x.begin(),x.end(),0);for(auto&x:vc)std::fill(x.begin(),x.end(),0);for(auto&x:ks)std::fill(x.begin(),x.end(),0);for(auto&x:vs)std::fill(x.begin(),x.end(),0);for(auto&s:engram_raw)for(auto&t:s)std::fill(t.begin(),t.end(),0);}
};
}

extern "C" void* needle_fast_create(const char*p){try{return new Model(p);}catch(...){return nullptr;}}
extern "C" void needle_fast_destroy(void*h){delete static_cast<Model*>(h);}
extern "C" int needle_fast_reset(void*h){if(!h)return-1;static_cast<Model*>(h)->reset();return 0;}
extern "C" int needle_fast_step(void*h,uint32_t t){if(!h)return-1;try{return static_cast<Model*>(h)->step(t);}catch(const std::exception&e){static_cast<Model*>(h)->error=e.what();return-1;}}
extern "C" int needle_fast_step_allowed(void*h,uint32_t t,const uint32_t*a,size_t n){if(!h)return-1;try{return static_cast<Model*>(h)->step(t,a,n);}catch(const std::exception&e){static_cast<Model*>(h)->error=e.what();return-1;}}
extern "C" int needle_fast_prefill(void*h,const uint32_t*t,size_t n,const uint32_t*a,size_t an){if(!h)return-1;try{return static_cast<Model*>(h)->prefill(t,n,a,an);}catch(const std::exception&e){static_cast<Model*>(h)->error=e.what();return-1;}}
extern "C" const char* needle_fast_error(void*h){return h?static_cast<Model*>(h)->error.c_str():"null model";}
