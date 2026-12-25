// Generic v1 resident LAMMPS provider: trusted script, numeric variable
// controls, atom-ID ordered positions/types, exact integer clock.
#include "viva_module.h"
#include <lammps/library.h>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <string>
#include <memory>
struct E{void*l=nullptr;uint64_t tick=0;int64_t itick=0;int n=0,dim=0;double dt=0;
 std::vector<double>lo,len,raw,pos,controls;std::vector<int>rt;std::vector<int64_t>types;
 std::vector<std::string>names;bool bound=false;
 ~E(){if(l)lammps_close(l);}};
static void err(char*e,size_t n,const char*s){if(n)std::snprintf(e,n,"%s",s);}
static void ck(E&e){if(lammps_has_error(e.l)){char b[2048];lammps_get_last_error_message(e.l,b,sizeof b);throw std::runtime_error(b);}}
static void *create(const char*cfg,char*msg,size_t cap){try{
 auto e=std::make_unique<E>();std::ifstream f(cfg);std::string script;int m;
 f>>std::quoted(script)>>e->n>>e->dim>>e->dt>>m;
 if(!f||e->n<=0||(e->dim!=2&&e->dim!=3)||e->dt<=0||m<=0||m>1024)throw std::runtime_error("invalid LAMMPS manifest");
 e->lo.resize(e->dim);e->len.resize(e->dim);for(int j=0;j<e->dim;++j){f>>e->lo[j]>>e->len[j];if(e->len[j]<=0)throw std::runtime_error("bad periodic extent");}
 e->names.resize(m);e->controls.resize(m);for(auto&s:e->names){f>>s;if(s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")!=std::string::npos)throw std::runtime_error("invalid variable name");}if(!f)throw std::runtime_error("incomplete manifest");
 char a[]="viva-lammps-native",b[]="-log",c[]="none",d[]="-screen",g[]="none",h[]="-nocite";char*argv[]={a,b,c,d,g,h};
 e->l=lammps_open_no_mpi(6,argv,nullptr);if(!e->l)throw std::runtime_error("LAMMPS startup failed");lammps_file(e->l,script.c_str());ck(*e);
 if(std::llround(lammps_get_natoms(e->l))!=e->n||std::abs(*static_cast<double*>(lammps_extract_global(e->l,"dt"))-e->dt)>1e-12)throw std::runtime_error("LAMMPS script/config mismatch");
 // This face requires IDs 1..N and a fixed particle count; LAMMPS gather validates mapping.
 e->raw.resize(e->n*3);e->pos.resize(e->n*e->dim);e->rt.resize(e->n);e->types.resize(e->n);return e.release();
 }catch(const std::exception&e){err(msg,cap,e.what());return nullptr;}}
static int bind(void*o,const char*p,const viva_view*v,char*msg,size_t cap){try{auto&e=*static_cast<E*>(o);auto n=e.controls.size();
 if(std::strcmp(p,"control")||v->dtype!=VIVA_F64||v->rank!=1||v->shape[0]!=n||v->bytes!=8*n||v->generation!=e.tick||!v->data)throw std::runtime_error("invalid control face/epoch");
 const auto*a=static_cast<const double*>(v->data);for(size_t i=0;i<n;++i){if(!std::isfinite(a[i]))throw std::runtime_error("nonfinite control");e.controls[i]=a[i];}e.bound=true;return 0;
 }catch(const std::exception&e){err(msg,cap,e.what());return 1;}}
static int advance(void*o,uint64_t begin,uint64_t end,char*msg,size_t cap){try{auto&e=*static_cast<E*>(o);
 if(begin!=e.tick||end<=begin||end>INT64_MAX||!e.bound)throw std::runtime_error("wrong interval or unbound control");
 for(size_t i=0;i<e.names.size();++i){char cmd[256];std::snprintf(cmd,sizeof cmd,"variable %s equal %.17g",e.names[i].c_str(),e.controls[i]);lammps_command(e.l,cmd);ck(e);}
 auto cmd="run "+std::to_string(end-begin)+" pre yes post no";lammps_command(e.l,cmd.c_str());ck(e);
 if(std::llround(lammps_get_natoms(e.l))!=e.n)throw std::runtime_error("dynamic particle count unsupported");
 e.tick=end;e.itick=end;e.bound=false;return 0;}catch(const std::exception&e){err(msg,cap,e.what());return 1;}}
static int read(void*o,const char*p,viva_view*v,char*msg,size_t cap){try{auto&e=*static_cast<E*>(o);*v={};v->generation=e.tick;
 if(!std::strcmp(p,"tick")){v->dtype=VIVA_I64;v->bytes=8;v->data=&e.itick;}
 else if(!std::strcmp(p,"positions")){lammps_gather_atoms(e.l,const_cast<char*>("x"),1,3,e.raw.data());ck(e);
  for(int i=0;i<e.n;++i)for(int j=0;j<e.dim;++j){double x=e.raw[3*i+j]-e.lo[j];e.pos[i*e.dim+j]=e.lo[j]+x-e.len[j]*std::floor(x/e.len[j]);}
  v->dtype=VIVA_F64;v->rank=2;v->shape[0]=e.n;v->shape[1]=e.dim;v->bytes=e.pos.size()*8;v->data=e.pos.data();}
 else if(!std::strcmp(p,"types")){lammps_gather_atoms(e.l,const_cast<char*>("type"),0,1,e.rt.data());ck(e);for(int i=0;i<e.n;++i)e.types[i]=e.rt[i];
  v->dtype=VIVA_I64;v->rank=1;v->shape[0]=e.n;v->bytes=e.n*8ULL;v->data=e.types.data();}
 else throw std::runtime_error("unknown LAMMPS port");return 0;}catch(const std::exception&e){err(msg,cap,e.what());return 1;}}
static void close_(void*o){delete static_cast<E*>(o);}
static const viva_module_v1 api={1,sizeof(viva_module_v1),"viva-lammps.native",create,advance,read,bind,close_};
extern "C" const viva_module_v1*viva_get_module_v1(){return &api;}
