// A single sweep over the superlevel components. The input is the integer
// logit after the common quantizer. No foreground reference is an argument.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>
using std::vector;
namespace {
struct State {
 int parent=-1, n=0, head=-1, tail=-1;
 int64_t sum=0;
 bool keep=false;
};
struct Sweep {
 const int h,w,m,penalty;
 const int16_t* value;
 const uint8_t *active,*base;
 int32_t* output;
 vector<State> sets;
 vector<int> next;
 vector<uint8_t> seed;
 Sweep(int h_,int w_,int p,const int16_t* v,const uint8_t* a,const uint8_t* b,int32_t* out)
 : h(h_),w(w_),m(h*w),penalty(p),value(v),active(a),base(b),output(out),
   sets(m),next(m,-1),seed(m,0) {}
 template<class F> inline void neighbors(int i,F visit) const {
  int r=i/w,c=i%w;
  for(int y=std::max(0,r-1);y<=std::min(h-1,r+1);y++)
   for(int x=std::max(0,c-1);x<=std::min(w-1,c+1);x++){
    int j=y*w+x;
    if(j!=i)visit(j);
   }
 }
 void witnesses(){
  if(!base)return;
  vector<uint8_t> used(m,0);
  vector<int> q;
  for(int i=0;i<m;i++){
   if(!base[i]||!active[i]||used[i])continue;
   q.clear();q.push_back(i);used[i]=1;
   int lowest=i;
   for(unsigned t=0;t<q.size();t++){
    int j=q[t];
    if(value[j]<value[lowest])lowest=j;
    neighbors(j,[&](int v){
     if(base[v]&&active[v]&&!used[v]){q.push_back(v);used[v]=1;}
    });
   }
   // At this level the entire old component belongs to one new component.
   seed[lowest]=1;
  }
 }
 inline int root(int i){
  int u=i;
  while(sets[u].parent!=u)u=sets[u].parent;
  while(i!=u){
   int j=sets[i].parent;
   sets[i].parent=u;
   i=j;
  }
  return u;
 }
 inline void emit(State& t, int level){
  for(int i=t.head;i>=0;i=next[i])output[i]=level;
  t.keep=true;t.head=t.tail=-1;
 }
 inline void before_join(State& t,int level){
  if(t.keep)return;
  // An unchanged component can meet the volume condition between two events.
  int64_t q=t.sum-penalty;
  if(q<int64_t(level)*t.n)return;
  int at=int(q/t.n);
  if(q%t.n<0)--at;
  emit(t,at);
 }
 int merge(int i,int j){
  if(sets[i].n<sets[j].n)std::swap(i,j);
  State& a=sets[i];State& b=sets[j];
  b.parent=i;
  a.n+=b.n;a.sum+=b.sum;a.keep|=b.keep;
  if(b.head!=-1){
   if(a.tail!=-1)next[a.tail]=b.head;
   else a.head=b.head;
   a.tail=b.tail;
  }
  return i;
 }
 void run(){
  witnesses();
  vector<int> top(65536,-1);
  int lo=65536,hi=-1;
  std::fill(output,output+m,-32769);
  for(int i=0;i<m;i++)if(active[i]){
   int j=int(value[i])+32768;
   next[i]=top[j];top[j]=i;
   lo=std::min(lo,j);hi=std::max(hi,j);
  }
  for(int z=hi;z>=lo;--z){
   int level=z-32768;
   for(int i=top[z];i!=-1;){
    int rest=next[i];next[i]=-1;
    int cur=i;
    State& s=sets[i];
    s.parent=i;s.n=1;s.sum=level;
    s.head=s.tail=i;s.keep=seed[i];
    neighbors(i,[&](int j){
     if(sets[j].parent<0)return;
     int r=root(j);
     if(r==cur)return;
     before_join(sets[r],level);
     cur=merge(cur,r);
    });
    State& t=sets[cur];
    if(t.keep||t.sum-int64_t(level)*t.n>=penalty)emit(t,level);
    i=rest;
   }
  }
  for(int i=0;i<m;i++)if(sets[i].parent==i)before_join(sets[i],-32768);
 }
};
}
extern "C" int opening(int h,int w,int p,const int16_t *logit,const uint8_t *valid,
                       const uint8_t *control,int32_t *result){
 if(h<1||w<1||int64_t(h)*w>10000000||p<0||!logit||!valid||!result)return -1;
 try{
  Sweep(h,w,p,logit,valid,control,result).run();
  return 0;
 }catch(...){return -2;}
}
