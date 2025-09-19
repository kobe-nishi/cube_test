#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>
#include <vector>
#include <cmath>
#include <helper_cuda.h> 
#include <helper_functions.h>
#include <thrust/extrema.h>
#include <thrust/device_ptr.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <map>

#include "mydef.h"
#include "malloc.h"

#include <omp.h>

#define THREAD 128

// #define PRESETTING

using namespace std;

template <typename T>
void SwapEnd(T& var)
{
  char* varArray = reinterpret_cast<char*>(&var);
  for(long i = 0; i < static_cast<long>(sizeof(var)/2); i++)
    std::swap(varArray[sizeof(var) - 1 - i],varArray[i]);
}

typedef struct
{
	string name;
	double *val;
} OUTPUT_DATA;
__global__ void calPositionGPU(
	      double *xop,
	const int     nn,
	const int     pow_on,
	const int     ndiv,
	const int    *ien,
	const int    *ien_offset,
	const double *Xcp,
	const double *ucp,
	const double *N,
	const double *dN_d1,
	const double *dN_d2,
	const double *dN_d3,
	const double  time,
    const double *Fgcp,
	const int     all,
    const int     fg_constracted,
          double  z_min,
    const double  dz
)
{
	int id = blockDim.x*blockIdx.x + threadIdx.x;
	if (id >= all) return;

	int ie = id / pow_on;
	int ig = id % pow_on;

	int ienoff = ien_offset[ie];
	int nen    = ien_offset[ie+1] - ienoff;
	int boff   = ig*nen + ienoff*pow_on;

	double x[3]{0};
	double dxi_dX[9]{0};
	double F[9]{0};
	double Fg[9]{0};
	double S[9]{0};
	double Dmat[81]{0};

	calStress(
		x, 
		dxi_dX, 
		F, 
		Fg, 
		S, 
		Dmat,
		nn, 
		nen, 
		ien+ienoff,
		Xcp, 
		ucp,
        Fgcp,
		N    +boff,
		dN_d1+boff,
		dN_d2+boff,
		dN_d3+boff,
        fg_constracted,
        z_min,
        dz
	);
	xop[3*id+0] = x[0];
	xop[3*id+1] = x[1];
	xop[3*id+2] = x[2];
}

void PositionGPU(IGA *iga, double *xop, double time)
{
	int max_on = pow(iga->div+1, iga->max_npd);
	int max_oe = pow(iga->div, iga->max_npd);
	int out_nn = iga->ne * max_on;
	
	dim3 dim_grid, dim_block;
	int all = out_nn;
	dim_block.x = THREAD;
	dim_grid.x = all/THREAD + MIN(1, all%THREAD);

	calPositionGPU<<< dim_grid, dim_block >>>(
		xop,
		iga->nn,
		max_on,
		iga->div,
		iga->ien,
		iga->ien_offset,
		iga->Xcp,
		iga->ucp,
		iga->opN,
		iga->opdN_d1,
		iga->opdN_d2,
		iga->opdN_d3,
		time,
        iga->Fg,
		all,
        iga->fg_constracted,
        iga->z_min,
        iga->dz
	);
	cudaDeviceSynchronize();
}

__global__ void calPositionDataGPU(
	      double *xop,
	      double *CauchyStress11,
	      double *CauchyStress22,
	      double *CauchyStress33,
	      double *detFg,
          double *detS,
          double *E_output,
	const int     nn,
	const int     pow_on,
	const int     ndiv,
	const int    *ien,
	const int    *ien_offset,
	const double *Xcp,
	const double *ucp,
	const double *N,
	const double *dN_d1,
	const double *dN_d2,
	const double *dN_d3,
	const double  time,
    const double *Fgcp,
	const int     all,
    const int     fg_constracted,
          double  z_min,
    const double  dz
)
{
	int id = blockDim.x*blockIdx.x + threadIdx.x;
	if (id >= all) return;

	int ie = id / pow_on;
	int ig = id % pow_on;

	int ienoff = ien_offset[ie];
	int nen    = ien_offset[ie+1] - ienoff;
	int boff   = ig*nen + ienoff*pow_on;

	double x[3]{0};
	double dxi_dX[9]{0};
	double F[9]{0};
	double Fg[9]{0};
	double S[9]{0};
	double Dmat[81]{0};

	calStress(
		x, 
		dxi_dX, 
		F, 
		Fg, 
		S, 
		Dmat,
		nn, 
		nen, 
		ien+ienoff,
		Xcp, 
		ucp,
        Fgcp,
		N    +boff,
		dN_d1+boff,
		dN_d2+boff,
		dN_d3+boff,
        fg_constracted,
        z_min,
        dz
	);
	xop[3*id+0] = x[0];
	xop[3*id+1] = x[1];
	xop[3*id+2] = x[2];

	double CauchyS11 = 0;
	double CauchyS22 = 0;
	double CauchyS33 = 0;

	#pragma unroll
	for (int i=0; i<3; i++){
		#pragma unroll
		for (int j=0; j<3; j++){
			CauchyS11 += F[0+3*i]*S[i+3*j]*F[0+3*j];
			CauchyS22 += F[1+3*i]*S[i+3*j]*F[1+3*j];
			CauchyS33 += F[2+3*i]*S[i+3*j]*F[2+3*j];
		}
	}

	double detF_inv = 1.0/determinant_3x3(F);
	CauchyStress11[id] = CauchyS11 * detF_inv;
	CauchyStress22[id] = CauchyS22 * detF_inv;
	CauchyStress33[id] = CauchyS33 * detF_inv;
	detFg[id]     = determinant_3x3(Fg);
    detS[id]     = determinant_3x3(S);

    double E = YOUNGS_MODULUS;
    double current_detFg = determinant_3x3(Fg);
    E_output[id] = E /current_detFg;
}

void outputPositionDataGPU(IGA *iga, double *xop, vector<OUTPUT_DATA> &pdata, vector<OUTPUT_DATA> &cdata, double time)
{
	int max_on = pow(iga->div+1, iga->max_npd);
	int max_oe = pow(iga->div, iga->max_npd);
	int out_nn = iga->ne * max_on;
	
	dim3 dim_grid, dim_block;
	int all = out_nn;
	dim_block.x = THREAD;
	dim_grid.x = all/THREAD + MIN(1, all%THREAD);

	calPositionDataGPU<<< dim_grid, dim_block >>>(
		xop,
		pdata[0].val,
		pdata[1].val,
		pdata[2].val,
        pdata[3].val,
        pdata[4].val,
        pdata[5].val,
		iga->nn,
		max_on,
		iga->div,
		iga->ien,
		iga->ien_offset,
		iga->Xcp,
		iga->ucp,
		iga->opN,
		iga->opdN_d1,
		iga->opdN_d2,
		iga->opdN_d3,
		time,
        iga->Fg,
		all,
        iga->fg_constracted,
        iga->z_min,
        iga->dz
	);
	cudaDeviceSynchronize();
}
void makeVtkData(
	vector<int> &OutputToDataId,
	vector<int> &DataToOutputId,
	const IGA    *iga,
	const double *xop
)
{
	int out_nn = iga->ne * pow(iga->div+1, iga->max_npd);
	int out_ne = iga->ne * pow(iga->div  , iga->max_npd);
	double NearZero = 1e-9;

	vector<int> dub;
	dub.resize(out_nn);
	for (int i=0; i<out_nn; i++){
		dub[i] = i;
	}

	int ndiv = iga->div+1;
	int ndiv2 = ndiv*ndiv;
	int ndiv3 = ndiv*ndiv2;
	for (int ie=0; ie<iga->ne; ie++){
		int tmpid = 0 + ndiv3*ie;
		double tmpix = xop[3*tmpid+0];
		double tmpiy = xop[3*tmpid+1];
		double tmpiz = xop[3*tmpid+2];

		for (int je=ie+1; je<iga->ne; je++){
			int tmpjd = 0 + ndiv3*je;
			double dx = xop[3*tmpjd+0] - tmpix;
			double dy = xop[3*tmpjd+1] - tmpiy;
			double dz = xop[3*tmpjd+2] - tmpiz;
			double d = sqrt(dx*dx + dy*dy + dz*dz);
			if( d > 0.5 ) continue;
		
			for (int ig=0; ig<ndiv3; ig++){
				int ix = ig%ndiv;
				int iz = ig/ndiv2;
				int iy = (ig-iz*ndiv2)/ndiv;
				if(ix==0 || ix==iga->div || iy==0 || iy==iga->div || iz==0 || iz==iga->div){
					int id = ig + ndiv3*ie;

					if(dub[id] != id) continue;

						double tmpx = xop[3*id+0];
						double tmpy = xop[3*id+1];
						double tmpz = xop[3*id+2];

						for (int jg=0; jg<ndiv3; jg++){
							int jx = jg%ndiv;
							int jz = jg/ndiv2;
							int jy = (jg-jz*ndiv2)/ndiv;
							if(jx==0 || jx==iga->div || jy==0 || jy==iga->div || jz==0 || jz==iga->div){
								int jd = jg + ndiv3*je;

								if(dub[jd] != jd) continue;
								double dx = xop[3*jd+0] - tmpx;
								double dy = xop[3*jd+1] - tmpy;
								double dz = xop[3*jd+2] - tmpz;
								double d = sqrt(dx*dx + dy*dy + dz*dz);

								if( d < NearZero ) dub[jd] = id;
									
							}
					}
				
				}
			
			}
		}
	}
	DataToOutputId.resize(out_nn);

	int cnt = 0;
	for (int i=0; i<out_nn; i++){
		if(dub[i] == i){
			OutputToDataId.push_back(i);
			DataToOutputId[i] = cnt;
			cnt++;
		}
	}
	for (int i=0; i<out_nn; i++){
		if(dub[i] != i){
			DataToOutputId[i] = DataToOutputId[dub[i]];
		}
	}
}

void outputVtk(
	Domain *cdo,
	IGA    *iga,
	double *xop,
	vector<OUTPUT_DATA> &point_data,
	vector<OUTPUT_DATA> &cell_data,
	vector<int> &OutputToDataId,
	vector<int> &DataToOutputId
)
{
	int nn_data = iga->ne * pow(iga->div+1, iga->max_npd);
	int nn_output = OutputToDataId.size();
	int ne_output = iga->ne * pow(iga->div  , iga->max_npd);

	bool swap;
	if(cdo->cfg.endian_this=="big"){
		swap = false;
	}else{
		swap = true;
	}

	std::ofstream vtkstream;
	char filename[256];
	int iter = cdo->iter/cdo->output_interval;
	sprintf(filename, "results/shape/%04d.vtk", iter);
	if(BINARY_OUTPUT){
		vtkstream.open(filename, std::ios::out | std::ios::binary);
	}else{
		vtkstream.open(filename, std::ios::out);	
	}
	
	if(!vtkstream){
		std::cout<<"OTUPUT ERROR"<<std::endl;
		return;
	}

	vtkstream<<"# vtk DataFile Version 3.0"<<std::endl;
	vtkstream<<"FEM"<<std::endl;
	if(BINARY_OUTPUT){
		vtkstream<<"BINARY"<<std::endl;
	}else{
		vtkstream<<"ASCII"<<std::endl;
	}
	vtkstream<<"DATASET UNSTRUCTURED_GRID"<<std::endl;
	vtkstream<<"POINTS "<<nn_output<<" double"<<std::endl;

	for (int i = 0; i < nn_output; i++){
		int id = OutputToDataId[i];
		double tmpx = xop[3*id+0];
		double tmpy = xop[3*id+1];
		double tmpz = xop[3*id+2];

		if(BINARY_OUTPUT){

			if(swap) SwapEnd(tmpx);
			if(swap) SwapEnd(tmpy);
			if(swap) SwapEnd(tmpz);
			vtkstream.write(reinterpret_cast<char*>(&tmpx), sizeof(double));
			vtkstream.write(reinterpret_cast<char*>(&tmpy), sizeof(double));
			vtkstream.write(reinterpret_cast<char*>(&tmpz), sizeof(double));
		
		}else{
			vtkstream<<tmpx<<" "<<tmpy<<" "<<tmpz<<std::endl;
		}

	}

	int nop_all = ne_output * 9;
	vtkstream<<"CELLS "<<ne_output<<" "<<nop_all<<std::endl;
	int offset = 0;
	for(int ie=0; ie<iga->ne; ie++){

		int div = iga->div+1;
		for(int i=0; i<iga->div; i++){
		for(int j=0; j<iga->div; j++){
		for(int k=0; k<iga->div; k++){
			vector<int> nop;
			nop.push_back(8);

			int node0 = k + div* j + div*div*i + offset;
			nop.push_back(DataToOutputId[node0                    ]);
			nop.push_back(DataToOutputId[node0 + 1                ]);
			nop.push_back(DataToOutputId[node0 + 1 + div          ]);
			nop.push_back(DataToOutputId[node0 +   + div          ]);
			nop.push_back(DataToOutputId[node0           + div*div]);
			nop.push_back(DataToOutputId[node0 + 1       + div*div]);
			nop.push_back(DataToOutputId[node0 + 1 + div + div*div]);
			nop.push_back(DataToOutputId[node0 +   + div + div*div]);

			if(BINARY_OUTPUT){
				for(int l=0; l<nop.size(); l++){
					int tmp = nop[l];
					if(swap) SwapEnd(tmp); 
					vtkstream.write(reinterpret_cast<char*>(&tmp), sizeof(int));
				}
			}else{
				for(int l=0; l<nop.size(); l++){
					vtkstream<<nop[l]<<" ";
				}
				vtkstream<<std::endl;
			}
		}
		}
		}
		offset += div*div*div;

	}

	vtkstream<<"CELL_TYPES "<<ne_output<<std::endl;
	for (int e=0; e<ne_output; e++) {
		int tmp = 12;
		if(BINARY_OUTPUT){
			if(swap) SwapEnd(tmp);
			vtkstream.write(reinterpret_cast<char*>(&tmp), sizeof(int));	
		}else{
			vtkstream<<tmp<<std::endl;
		}
	}

	if(point_data.size()>0){
		vtkstream<<"POINT_DATA "<<nn_output<<std::endl;

		for (int id=0; id<point_data.size(); id++){
		
			vtkstream<<"SCALARS "<<point_data[id].name<<" float"<<std::endl;
			vtkstream<<"LOOKUP_TABLE default"<<std::endl;	

			for (int i=0; i<nn_output; i++) {
				int iop = OutputToDataId[i];
				float tmp = point_data[id].val[iop];
				if(BINARY_OUTPUT){
					if(swap) SwapEnd(tmp); 
					vtkstream.write(reinterpret_cast<char*>(&tmp), sizeof(float));
				}else{
					vtkstream<<tmp<<std::endl;
				}
			
			}

		}
	}

	if(cell_data.size()>0){
		vtkstream<<"CELL_DATA "<<ne_output<<std::endl;

		for (int id=0; id<cell_data.size(); id++){
			
			vtkstream<<"SCALARS "<<cell_data[id].name<<" float"<<std::endl;
			vtkstream<<"LOOKUP_TABLE default"<<std::endl;

			for (int i=0; i<ne_output; i++){
				float tmp = cell_data[id].val[i];
				if(BINARY_OUTPUT){
					if(swap) SwapEnd(tmp); 
					vtkstream.write(reinterpret_cast<char*>(&tmp), sizeof(float));
				}else{
					vtkstream<<tmp<<std::endl;
				}
			}
		}
	}

	vtkstream.close();
}

void output_shape(
	Domain *cdo,
	IGA    *iga
)
{
	int out_nn = iga->ne * pow(iga->div+1, iga->max_npd);
	int out_ne = iga->ne * pow(iga->div  , iga->max_npd);

	static bool is_firststep = true;
	static double *xop;
	static vector<OUTPUT_DATA> point_data;
	static vector<OUTPUT_DATA> cell_data;

	if(is_firststep){

		MallocManaged(&xop, 3*out_nn);

		// int n_cdata = 4;
		// cell_data.resize(n_cdata);
		// cell_data[0].name = "CauchyStress11";
		// cell_data[1].name = "CauchyStress22";
		// cell_data[2].name = "CauchyStress33";
		// cell_data[3].name = "detFg";

		// if(cell_data.size()>0){
		// 	for (int i=0; i<cell_data.size(); i++){
		// 		MallocManaged(&cell_data[i].val, out_ne);
		// 	}
		// }

		int n_pdata = 6;
		point_data.resize(n_pdata);
		point_data[0].name = "CauchyStress11";
		point_data[1].name = "CauchyStress22";
		point_data[2].name = "CauchyStress33";
		point_data[3].name = "detFg";
        point_data[4].name = "detS";
        point_data[5].name = "E";

		if(point_data.size()>0){
			for(int i=0; i<point_data.size(); i++){
				MallocManaged(&point_data[i].val, out_nn);
			}
		}

		is_firststep = false;
	}else{
		
		if(cell_data.size()>0){
			for (int i=0; i<cell_data.size(); i++){
				checkCudaErrors(cudaMemset(cell_data[i].val, 0, sizeof(double)*out_ne));
			}
		}
		
		if(point_data.size()>0){
			for (int i=0; i<point_data.size(); i++){
				checkCudaErrors(cudaMemset(point_data[i].val, 0, sizeof(double)*out_nn));
			}
		}
	}

	outputPositionDataGPU(iga, xop, point_data, cell_data, cdo->time);

	static bool is_firststep0 = true;
	static vector<int> OutputToDataId;
	static vector<int> DataToOutputId;
	if(is_firststep0){

#ifdef PRESETTING	
		cout << "Setting initial metrics... ";
		makeVtkData(OutputToDataId, DataToOutputId, iga, xop);
		is_firststep0 = false;
		cout << "Done" << endl;
#else		
		OutputToDataId.resize(out_nn);
		DataToOutputId.resize(out_nn);
		for (int i=0; i<out_nn; i++){
			OutputToDataId[i] = i;
			DataToOutputId[i] = i;
		}
#endif
	}
	outputVtk(cdo, iga, xop, point_data, cell_data, OutputToDataId, DataToOutputId);

}

void output_cp(Domain *cdo, IGA *iga)
{
	{
		int iter = cdo->iter/cdo->output_interval;
		char filename[256];
		sprintf(filename, "results/cp/cp%04d.particles", iter);
		FILE *fp;
		fp = fopen(filename, "w");
		if (fp == NULL) {
			printf("file open error %s\n", filename);
			exit(1);
		}
		fprintf(fp, "variables = x, y, z\n");

		for (int i = 0; i < iga->nn; i++) {
			double x = iga->Xcp[i] + iga->ucp[i];
			double y = iga->Xcp[i + iga->nn] + iga->ucp[i + iga->nn];
			double z = iga->Xcp[i + 2*iga->nn] + iga->ucp[i + 2*iga->nn];
			fprintf(fp, "%e %e %e\n", x, y, z);
		}
		fclose(fp);
	}

	{
		int iter = cdo->iter/cdo->output_interval;
		char filename[256];
		sprintf(filename, "results/cp/cp%04d.bin", iter);

		std::ofstream ofs;
		ofs.open(filename, std::ios::out | std::ios::binary);

		if(!ofs){
			std::cout<<"OUTPUT ERROR"<<std::endl;

		}else{

			for (int i = 0; i < iga->nn; i++) {
				ofs.write((char *) &iga->ucp[i            ], sizeof(double) );
				ofs.write((char *) &iga->ucp[i +   iga->nn], sizeof(double) );
				ofs.write((char *) &iga->ucp[i + 2*iga->nn], sizeof(double) );
				// ofs<<iga->cp[i].x<<iga->cp[i].y<<iga->cp[i].z<<std::endl;
			}
		}

		ofs.close();
	}
	// {
	// 	int iter = cdo->iter/cdo->output_interval;
	// 	char filename[256];
	// 	sprintf(filename, "results/Fg/Fg%04d.bin", iter);

	// 	std::ofstream ofs;
	// 	ofs.open(filename, std::ios::out | std::ios::binary);

	// 	if(!ofs){
	// 		std::cout<<"OUTPUT ERROR"<<std::endl;

	// 	}else{

	// 		for (int i = 0; i < iga->nn; i++) {
	// 			ofs.write((char *) &iga->Fg[i            ], sizeof(double) );
	// 			ofs.write((char *) &iga->Fg[i +   iga->nn], sizeof(double) );
	// 			ofs.write((char *) &iga->Fg[i + 2*iga->nn], sizeof(double) );
	// 			// ofs<<iga->cp[i].x<<iga->cp[i].y<<iga->cp[i].z<<std::endl;
	// 		}
	// 	}
	
	// ofs.close();
	// }
    {
		int iter = cdo->iter/cdo->output_interval;
		char filename[256];
		sprintf(filename, "results/Fg/Fg%04d.bin", iter);

		std::ofstream ofs;
		ofs.open(filename, std::ios::out | std::ios::binary);

		if(!ofs){
			std::cout<<"OUTPUT ERROR"<<std::endl;

		}else{

			for (int i = 0; i < iga->nn; i++) {
				ofs.write((char *) &iga->Fg[i            ], sizeof(double) );
				ofs.write((char *) &iga->Fg[i +   iga->nn], sizeof(double) );
				ofs.write((char *) &iga->Fg[i + 2*iga->nn], sizeof(double) );
				// ofs<<iga->cp[i].x<<iga->cp[i].y<<iga->cp[i].z<<std::endl;
			}
		}
	
        ofs.close();
	}
    {
		int iter = cdo->iter/cdo->output_interval;
		char filename[256];
		sprintf(filename, "results/Fg/Fg%04d.particles", iter);
		FILE *fp;
		fp = fopen(filename, "w");
		if (fp == NULL) {
			printf("file open error %s\n", filename);
			exit(1);
		}
		fprintf(fp, "variables = x, y, z\n");

		for (int i = 0; i < iga->nn; i++) {
			double x = iga->Xcp[i] + iga->Fg[i];
			double y = iga->Xcp[i + iga->nn] + iga->Fg[i + iga->nn];
			double z = iga->Xcp[i + 2*iga->nn] + iga->Fg[i + 2*iga->nn];
			fprintf(fp, "%e %e %e\n", x, y, z);
		}
		fclose(fp);

}
// バイナリファイルに出力
// {
//     int iter = cdo->iter / cdo->output_interval;
//     char filename[256];
//     sprintf(filename, "results/Fg_r/Fg%04d.particles", iter);

//     FILE *fp;
//     fp = fopen(filename, "w");
//     if (fp == NULL) {
//         printf("file open error %s\n", filename);
//         exit(1);
//     }
//     std::map<double, double> r_to_fgy;
//     // ヘッダ出力
//     fprintf(fp, "variables = r, Fg_y\n");

//     const double z_target = 0.5;
//     const double epsilon = 1e-2; // z方向の許容誤差

//     for (int i = 0; i < iga->nn; i++) {
//         // 初期座標
//         double x0 = iga->Xcp[i];
//         double y0 = iga->Xcp[i + iga->nn];
//         double z0 = iga->Xcp[i + 2 * iga->nn];

//         double r_smooth = 0.0;
//         // z=0.5 近傍だけ抽出
//         if (fabs(z0 - z_target) < epsilon) {
//             double r = sqrt(x0 * x0 + y0 * y0);
//             double Fg_y = iga->Fg[3 * i + 1];

//             if(r_to_fgy.find(r) == r_to_fgy.end()){
//                 r_to_fgy[r] = Fg_y;
//             }
//         }
//     }

//     for(const auto& pair : r_to_fgy){
//         double r = pair.first;
//         double Fg_y = pair.second;

//         // 出力
//         fprintf(fp, "%e %e\n", r, Fg_y);
//     }

     
//     fclose(fp);
// }

}

// void output_length(
//     Domain *cdo,
//     IGA    *iga
// )
// {

//     double z_min = 1e10;
//     double z_max = -1e10;
//     for(int i=0; i<iga->nn; i++){
//         double z = iga->Xcp[i + 2*iga->nn] + iga->ucp[i + 2*iga->nn];
//         if(z < z_min) z_min = z;
//         if(z > z_max) z_max = z;
//     }

//     double z_length = z_max - z_min;
//     printf("z_length : %e\n", z_length);

//     double r_min = 1e10;

//     for(int i=0; i<iga->nn; i++){
//         double x = iga->Xcp[i] + iga->ucp[i];
//         double y = iga->Xcp[i + iga->nn] + iga->ucp[i + iga->nn];
//         double r = sqrt(x*x + y*y);
//         if(r < r_min) r_min = r;
//     }
//     printf("inner_diameter : %e\n", 2*r_min);
// }

void Output(Domain *cdo, IGA *iga)
{
	output_shape(cdo, iga);
	output_cp(cdo, iga);
}

