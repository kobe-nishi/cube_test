#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>
#include <math.h>
#include <helper_cuda.h> 
#include <helper_functions.h>

#include <omp.h>
#include <random>

#include "mydef.h"
#include "malloc.h"

using namespace std;

void set_move_boundary_condition(IGA *iga, int max_time)
{   
    printf("startNewBoundaryCondition");
	double NearZero = 1e-6;
	vector<int>    pos_D, pos_N;
	vector<double> val_D, val_N;

	for (int i=0; i<iga->nn; i++){
		double x = iga->Xcp[i          ];
		double y = iga->Xcp[i+iga->nn];
		double z = iga->Xcp[i+2*iga->nn];
		double norm2 = sqrt(x*x + y*y);
		double t = atan2(y,x);

		// //===== Dirichlet Boundary Condition =====		
		if( fabs(z) < NearZero){
			pos_D.push_back(i          ); val_D.push_back(0);
			pos_D.push_back(i+  iga->nn); val_D.push_back(0);
			pos_D.push_back(i+2*iga->nn); val_D.push_back(0);
        }else if( z > 0.5){
			// pos_D.push_back(i          ); val_D.push_back(0);
			// pos_D.push_back(i+  iga->nn); val_D.push_back(sin(4*M_PI*(x-0.125))+1);
			// pos_D.push_back(i+2*iga->nn); val_D.push_back(0);
        }else if(fabs(z - 1.0) < NearZero ){
			pos_D.push_back(i          ); val_D.push_back(0);
			pos_D.push_back(i+  iga->nn); val_D.push_back(0);
			pos_D.push_back(i+2*iga->nn); val_D.push_back(0);
		}

	}

	int nbc_D = pos_D.size();
	iga->bc.nbc_dir = nbc_D;
	if(nbc_D>0){
		MallocManaged(&iga->bc.pos_dir, nbc_D);
		MallocManaged(&iga->bc.val_dir, nbc_D);
		MallocManaged(&iga->bc.dval_dir, nbc_D);
		for (int i=0; i<nbc_D; i++){
			iga->bc.pos_dir[i]  = pos_D.at(i);
			iga->bc.val_dir[i]  = 0.0;
			iga->bc.dval_dir[i] = val_D.at(i)/static_cast<double>(max_time);
		}
	}
	
	int nbc_N = pos_N.size();
	iga->bc.nbc_neu = nbc_N;
	if(nbc_N > 0){
		MallocManaged(&iga->bc.pos_neu, nbc_N);
		MallocManaged(&iga->bc.val_neu, nbc_N);
		MallocManaged(&iga->bc.dval_neu, nbc_N);
		for (int i=0; i<nbc_N; i++){
			iga->bc.pos_neu[i]  = pos_N.at(i);
			iga->bc.val_neu[i]  = 0.0;
			iga->bc.dval_neu[i] = val_N.at(i)/static_cast<double>(max_time);
		}
	}

}

void IGA_init2 (Domain *cdo, IGA *iga)
{
	iga->gn   = GN;
	iga->div  = DIV;
	// read_cfg(cdo->cfg);

	iga->nn      = cdo->cfg.nn;
	iga->ne      = cdo->cfg.ne;
	iga->nsd     = cdo->cfg.nsd;

	// //===== Malloc Host =============================================
	// read_nien_nenmax(iga->nien, iga->nen_max, iga->ne, cdo->cfg);
	// MallocUnified_IGA(iga);

	// //===== Read input =========================================
	// vector<ELE> ele; ele.resize(iga->ne);
	// read_p(ele, iga->npd, iga->ne, iga->nsd, iga->max_npd, cdo->cfg);
	// read_ien(iga->ien, cdo->cfg);
	// read_ienoffset(iga->ien_offset, iga->ne, cdo->cfg);
	// if(cdo->cfg.nurbs){
	// 	read_w(iga->weight, iga->nn, cdo->cfg);
	// 	read_c(ele, iga->ne, iga->ien_offset, cdo->cfg);
	// }
	// read_cp(iga->Xcp, iga->nn, iga->nsd, cdo->cfg);

	// //===== Set CSR data & basis funciton ==============
	// matrix_init(iga);
	// set_init_basis(iga, cdo, ele);
    // set_gauss_weight(iga->gw_volume , 3, iga->gn);

	// //===== Set Condition ==============================
	set_move_boundary_condition(iga, cdo->itermax);

	cudaDeviceSynchronize();

}

void MoveInitialize (Domain *cdo, IGA *iga)
{
	// cdo->endtime = ENDTIME;
	// cdo->dt      = DT;
	// cdo->itermax = cdo->endtime/cdo->dt;
	// cdo->output_interval = OUTPUT_INTERVAL;
	// cdo->iter    = 0;
	// cdo->time    = 0;

	IGA_init2(cdo, iga);
}
