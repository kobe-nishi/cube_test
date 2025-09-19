#pragma once

#include "params.h"

#if __CUDA__ARCH__ < 600
#include "atomic_add_double.h"
#endif

//===== Device No. ========
#define DEV 0

//===== Matrix solver =====
// #define CU
#define BICG

typedef struct
{
	std::string indir;
	std::string type;
	int         nn;
	int         ne;
	std::string endian;
	std::string endian_this;
	bool        nurbs;
	int         nsd;
	int         max_npd;
	std::string cxyz;
	std::string weights;
	std::string ien;
	std::string ien_offset;
	std::string c;
	std::string c_offset;
	std::string order;
} Cfg;

typedef struct
{
	int    device;
	bool   restart;
	int    iter;
	int    itermax;
	double time;
    double old_time;
	double dt;
	int    output_interval;
	int    endtime;
	Cfg    cfg;
} Domain;

typedef struct
{
  int     num_row;
  int     nnz;
  int    *row_ptr;
  int    *col_idx;
  double *a;
  double *b;
  double *x;
  double *mass_mat;
} CSR;

typedef struct
{
	int     nbc_dir;
	int    *pos_dir;
	double *val_dir;
    double *val_dir_old;
	double *dval_dir;

	int     nbc_neu;
	int    *pos_neu;
	double *val_neu;
    double *val_neu_old;
	double *dval_neu;
} BC;

typedef struct
{
	BC      bc;
	CSR     csr;

	int     n;
	int     no;
	int     nc;

	int     div;
	int     gn;
	int     nn;
	int 	  ne;
	int     nsd;
	int     max_npd;
	int     nien;
	int     nen_max;

	int    *npd;
	int    *ien;
	int    *ien_offset;
	double *weight;
	
	double *Xcp;
	double *ucp;
    double *ucp_old;
    double *Fg;
    double *Fg_old;
    double *Fg_constracted_old;
    double *Fg_axial;
    double *Fg_smallx;
    double *Fg_smally;
    double *Fg_smallz;
    double *logitudinal_goal;
    int    *logitudinal_check;
    double *axial_goal;
    double *Fg_circle;
    double *circuler_goal;
    int    *circuler_check;
    double *circle_goal;
    int     updateFg;
    int     flag_steady;
    float  *steady_diff;
    int    fg_constracted;
    int     stepEnd;
    int     flag_steady_check;
    double  z_min;
    double  dz;
	double *v;
	double *a;

	double *gw_volume;
	
	double *gpN;
	double *gpdN_d1;
	double *gpdN_d2;
	double *gpdN_d3;
	double *gpddN_d1d1;
	double *gpddN_d1d2;
	double *gpddN_d2d1;
	double *gpddN_d2d2;

	double *opN;
	double *opdN_d1;
	double *opdN_d2;
	double *opdN_d3;
	double *opddN_d1d1;
	double *opddN_d1d2;
	double *opddN_d2d1;
	double *opddN_d2d2;

} IGA;

#include "fem.h"
#include "etc.h"
#include "output.h"
#include "bicgstab.h"
#include "init.h"
#include "move.h"