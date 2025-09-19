#include <cuda.h>
#include <helper_cuda.h>
#include <helper_functions.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "malloc.h"
#include "mydef.h"

void MallocUnified_IGA(IGA *iga){
  int npd = iga->max_npd;
  int gn = iga->gn;
  int div = iga->div;
  int nbop = iga->nien * std::pow(div + 1, npd);
  int nbgp = iga->nien * std::pow(gn, npd);
  int num_goal = NUM_GOAL;

  MallocManaged(&iga->Xcp, iga->nn * 3);
  MallocManaged(&iga->ucp, iga->nn * 3);
  MallocManaged(&iga->ucp_old, iga->nn * 3);
  MallocManaged(&iga->Fg,  iga->nn*3);
  MallocManaged(&iga->Fg_old, iga->nn * 3);
  MallocManaged(&iga->Fg_constracted_old, iga->nn * 3);
  MallocManaged(&iga->Fg_circle,1);
  MallocManaged(&iga->Fg_axial,1);
  MallocManaged(&iga->Fg_smallx,1);
  MallocManaged(&iga->Fg_smally,1);
  MallocManaged(&iga->Fg_smallz,1);
    
  MallocManaged(&iga->logitudinal_goal, num_goal);
  MallocManaged(&iga->logitudinal_check, num_goal);
  MallocManaged(&iga->axial_goal, 1);
  MallocManaged(&iga->circuler_goal, num_goal);
  MallocManaged(&iga->circuler_check, num_goal);
  MallocManaged(&iga->circle_goal, 1);
  MallocManaged(&iga->steady_diff,1);

  MallocManaged(&iga->v, iga->nn * 3);
  MallocManaged(&iga->a, iga->nn * 3);
 
  MallocManaged(&iga->weight, iga->nn);
  MallocManaged(&iga->npd, iga->ne);
  MallocManaged(&iga->ien_offset, iga->ne + 1);
  MallocManaged(&iga->ien, iga->nien);
  MallocManaged(&iga->gw_volume, gn * gn * gn);
  MallocManaged(&iga->opN, nbop);
  MallocManaged(&iga->opdN_d1, nbop);
  MallocManaged(&iga->opdN_d2, nbop);
  MallocManaged(&iga->opdN_d3, nbop);
  if (iga->max_npd < 3) {
    MallocManaged(&iga->opddN_d1d1, nbop);
    MallocManaged(&iga->opddN_d1d2, nbop);
    MallocManaged(&iga->opddN_d2d1, nbop);
    MallocManaged(&iga->opddN_d2d2, nbop);
  }
  MallocManaged(&iga->gpN, nbgp);
  MallocManaged(&iga->gpdN_d1, nbgp);
  MallocManaged(&iga->gpdN_d2, nbgp);
  MallocManaged(&iga->gpdN_d3, nbgp);
  if (iga->max_npd < 3) {
    MallocManaged(&iga->gpddN_d1d1, nbgp);
    MallocManaged(&iga->gpddN_d1d2, nbgp);
    MallocManaged(&iga->gpddN_d2d1, nbgp);
    MallocManaged(&iga->gpddN_d2d2, nbgp);
  }
}
void MallocUnified_CSR(IGA *iga)
{
  MallocManaged(&iga->csr.row_ptr, iga->csr.num_row + 1);
  MallocManaged(&iga->csr.col_idx, iga->csr.nnz);
  MallocManaged(&iga->csr.a, iga->csr.nnz);
  MallocManaged(&iga->csr.b, iga->csr.num_row);
  MallocManaged(&iga->csr.x, iga->csr.num_row);

  MallocManaged(&iga->csr.mass_mat, iga->csr.nnz);
}