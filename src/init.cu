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

typedef struct
{
	std::vector<double> C;
	std::vector<int> p;
	int neb = 1;
} ELE;

template <typename T>
T endian_converter(const T d)
{
	T a;
	unsigned char *dst = (unsigned char *) &a;
	unsigned char *src = (unsigned char *) &d;
	int size = sizeof(T);
	for (int i = 0; i < size; i++) {
		dst[i] = src[size - 1 - i];
	}
	return a;
}
inline vector< string > split (const string &str, char delimiter)
{
	vector<string> v;
	stringstream ss(str);
	string buffer;
	while(getline(ss, buffer, delimiter)) {
		v.push_back(buffer);
	}
	return v;
}
bool to_bool (string str) {
	transform(str.begin(), str.end(), str.begin(), ::tolower);
	istringstream is(str);
	bool b;
	is >> boolalpha >> b;
	return b;
}

void read_cfg(Cfg &cfg)
{
	{
		ifstream ifs("input/indir");
		assert(!ifs.fail());
		string str;
		while(getline(ifs, str)) { 
	  	if (str.find("=") == string::npos) continue;;
	  	vector<string> v = split(str, '=');
	  	if (v.at(0).find("inputdir") != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.indir = v.at(1);}
	}
		ifs.close();
	}
	{
		string filename = "input/" + cfg.indir + "/patch.cfg";
		cout << "cfg file " << filename << endl;;
		ifstream ifs(filename.c_str());
		assert(!ifs.fail());
		string str;
		while(getline(ifs, str)) {
	  	if (str.find("=") == string::npos) continue;
			vector<string> v = split(str, '=');
	  	if (     v.at(0).find("type")                       != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.type       = v.at(1);}
	  	else if (v.at(0).find("endian")                     != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.endian     = v.at(1);}
	  	else if (v.at(0).find("cxyz")                       != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.cxyz       = v.at(1);}
	  	else if (v.at(0).find("weights")                    != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.weights    = v.at(1);}
	  	else if (v.at(0).find("ien_offset")                 != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.ien_offset = v.at(1);}
	  	else if (v.at(0).find("ien")                        != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.ien        = v.at(1);}
	  	else if (v.at(0).find("extraction-operator_offset") != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.c_offset   = v.at(1);}
	  	else if (v.at(0).find("extraction-operator")        != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.c          = v.at(1);}
	  	else if (v.at(0).find("order")                      != string::npos) {v.at(1).erase(remove(v.at(1).begin(), v.at(1).end(), ' '), v.at(1).end()); cfg.order      = v.at(1);}
	  	else if (v.at(0).find("nn")      != string::npos) {cfg.nn      = stoi(v.at(1));}
	  	else if (v.at(0).find("ne")      != string::npos) {cfg.ne      = stoi(v.at(1));}
	  	else if (v.at(0).find("NURBS")   != string::npos) {cfg.nurbs   = to_bool(v.at(1));}
	  	else if (v.at(0).find("nsd")     != string::npos) {cfg.nsd     = stoi(v.at(1));}
	  	else if (v.at(0).find("max_npd") != string::npos) {cfg.max_npd = stoi(v.at(1));}
	  }
		ifs.close();
	}
	cout <<"type       : "<< cfg.type  << endl;
	cout <<"nn         : "<< cfg.nn    << endl;
	cout <<"ne         : "<< cfg.ne    << endl;
	cout <<"endian     : "<< cfg.endian<< endl;
	cout <<"nurbs      : "<< cfg.nurbs << endl;
	cout <<"nsd        : "<< cfg.nsd     <<endl;
	cout <<"max_npd    : "<< cfg.max_npd <<endl;
	cout <<"cxyz       : "<< cfg.cxyz    <<endl;
	cout <<"weights    : "<< cfg.weights <<endl;
	cout <<"ien        : "<< cfg.ien     <<endl;
	cout <<"ien_offset : "<< cfg.ien_offset <<endl;
	cout <<"C          : "<< cfg.c       <<endl;
	cout <<"C_offset   : "<< cfg.c_offset<<endl;
	cout <<"order      : "<< cfg.order   <<endl;;

	union {
		char c[2];
		short s;
	} u;
	u.s = 0x0102;
	if (u.c[0] == 0x01 && u.c[1] == 0x02){
		cfg.endian_this = "big";
	}else if (u.c[0] == 0x02 && u.c[1] == 0x01){
		cfg.endian_this = "little";
	}else{
		cfg.endian_this = "unknown";
	}
}


void read_cp(double *cp, const int nn, const int nsd, const Cfg &cfg)
{
	string filename = "input/" + cfg.indir + "/" + cfg.cxyz;
	ifstream file;
	
	file.open(filename.c_str(), ios::in | ios::binary);

	if (!file)
		cerr << "Not able to read" << endl;

	else
	{
		double *cxyz;
		double cxyz_l;
		cxyz = new double[nn * nsd];
		int cnt = 0;
		while (!file.eof())
		{
			file.read(reinterpret_cast<char*>(&cxyz_l), sizeof(double) );
			if (file.eof()) break;
			double tmp = cxyz_l;
			if(cfg.endian != cfg.endian_this) tmp = endian_converter(cxyz_l);
			cxyz[cnt] = tmp;
			cnt++;
		}
		file.close();
		for (int i = 0; i < nn; i++) {
			cp[i     ] = cxyz[i*nsd    ];
			cp[i+nn  ] = cxyz[i*nsd + 1];
			cp[i+nn*2] = cxyz[i*nsd + 2];
		}
		delete[] cxyz;
	}
}
void read_w(double *w, int nn, Cfg &cfg)
{
	ifstream file;
	string filename = "input/" + cfg.indir + "/" + cfg.weights;
	file.open(filename.c_str(), ios::in | ios::binary);

	if (!file)
		cerr << "Not able to read" << endl;
	else
	{
		double w_l;
		int cnt = 0;
		while (!file.eof())
		{
			file.read(reinterpret_cast<char*>(&w_l), sizeof(double) );
			if (file.eof()) break;
			double tmp = w_l;
			if(cfg.endian != cfg.endian_this) tmp = endian_converter(w_l);
			w[cnt] = tmp;
			cnt++;
		}
		file.close();
	}
}
void read_p(vector<ELE> &ele, int *npd, int ne, int nsd, int max_npd, Cfg &cfg)
{
	ifstream file;
	string filename = "input/" + cfg.indir + "/" + cfg.order;

	file.open(filename, ios::in | ios::binary);

	if (!file)
		cerr << "Not able to read" << endl;
	else
	{
		int *p = new int[ne * max_npd];
		int p_l;
		int cnt = 0;

		while (!file.eof())
		{
			file.read(reinterpret_cast<char*>(&p_l), sizeof(int) );
			if (file.eof()) break;
			int tmp = p_l;
			if(cfg.endian != cfg.endian_this) tmp = endian_converter(p_l);
			p[cnt] = tmp;
			cnt++;
		}
		file.close();

		for (int e = 0; e < ne; e++) {
			npd[e] = 0;
			ele[e].neb = 1;

			for (int i=0; i<max_npd; i++){
				int tmp = p[e*max_npd+i];
				ele[e].p.push_back(tmp);
				ele[e].neb *= (tmp+1);
				if(tmp != 0) npd[e]++;
			}
		}

		delete[] p;
	}
}

void read_ien(int *ien, Cfg &cfg)
{
	ifstream file;
	string filename = "input/" + cfg.indir + "/" + cfg.ien;
	
	file.open(filename, ios::in | ios::binary);

	if (!file)
		cerr << "Not able to read" << endl;
	else
	{
		int ien_l;
		int cnt = 0;
		while (!file.eof())
		{
			file.read(reinterpret_cast<char*>(&ien_l), sizeof(int) );
			if (file.eof()) break;
			int tmp = ien_l;
			if(cfg.endian != cfg.endian_this) tmp = endian_converter(ien_l);
			ien[cnt] = tmp;
			cnt++;
		}
	}
	file.close();
}
void read_ienoffset(int *ien_offset, int ne, Cfg &cfg)
{
	ifstream file;
	string filename = "input/" + cfg.indir + "/" + cfg.ien_offset;
	
	file.open(filename, ios::in | ios::binary);

	if (!file)
		cerr << "Not able to read" << endl;

	else
	{
		int ienoff_l;
		int cnt = 0;
		while (!file.eof())
		{
			file.read(reinterpret_cast<char*>(&ienoff_l), sizeof(int) );
			if (file.eof()) break;
			int tmp = ienoff_l;
			if(cfg.endian != cfg.endian_this) tmp = endian_converter(ienoff_l);
			ien_offset[cnt] = tmp;
			cnt++;
		}
	}
}
void read_nien_nenmax(int &nien, int &nen_max, int ne, Cfg &cfg)
{
	ifstream file;
	string filename = "input/" + cfg.indir + "/" + cfg.ien_offset;
	int ien_offset[ne+1];
	file.open(filename, ios::in | ios::binary);

	if (!file)
		cerr << "Not able to read" << endl;

	else
	{
		int ienoff_l;
		int cnt = 0;
		while (!file.eof())
		{
			file.read(reinterpret_cast<char*>(&ienoff_l), sizeof(int) );
			if (file.eof()) break;
			int tmp = ienoff_l;
			if(cfg.endian != cfg.endian_this) tmp = endian_converter(ienoff_l);
			ien_offset[cnt] = tmp;
			cnt++;
		}
	}
	
	nien = ien_offset[ne];
	int nen1, nen2;
	nen2 = 0;
	for (int e = 0; e < ne; e++) {
		nen1 = ien_offset[e+1] - ien_offset[e];
		nen2 = MAX(nen1, nen2);
	}
	nen_max = nen2;
}
void read_c(vector<ELE> &ele, int ne, int *ien_offset, Cfg &cfg)
{
	ifstream file;
	string filename = "input/" + cfg.indir + "/" + cfg.c_offset;
	file.open(filename, ios::in | ios::binary);
	int *c_offset;
	c_offset = new int [ne + 1];

	if (!file)
		cerr << "Not able to read" << endl;

	else
	{
		int coff_l;
		int cnt = 0;
		while (!file.eof())
		{
			file.read(reinterpret_cast<char*>(&coff_l), sizeof(int) );
			if (file.eof()) break;
			int tmp = coff_l;
			if(cfg.endian != cfg.endian_this) tmp = endian_converter(coff_l);
			c_offset[cnt] = tmp;
			cnt++;
		}
	}
	file.close();

	filename = "input/" + cfg.indir + "/" + cfg.c;
	file.open(filename, ios::in | ios::binary);
	double *c;
	int nc = c_offset[ne];
	c = new double [nc];

	if (!file)
		cerr << "Not able to read" << endl;
	else
	{
		double c_l;
		int cnt = 0;
		while (!file.eof())
		{
			file.read(reinterpret_cast<char*>(&c_l), sizeof(double) );
			if (file.eof()) break;
			double tmp = c_l;
			if(cfg.endian != cfg.endian_this) tmp = endian_converter(c_l);
			c[cnt] = tmp;
			cnt++;
		}
	}
	file.close();
	
	for (int e = 0; e < ne; e++) {
		int off = c_offset[e];
		int nen = ien_offset[e+1] - ien_offset[e];
		int nb = ele.at(e).neb;
		ele.at(e).C.resize(nen*nb);
		for (int i = 0; i < nen; i++) {
			for (int j = 0; j < nb; j++) {
				int id = j + i*nb;
				ele.at(e).C[id] = c[off + nb*i + j];
			}
		}
	}
	delete[] c_offset;
	delete[] c;
}

void set_Bernstein(vector<double> &B, int p, double t)
{
	if (p == 1) {
		double mt = (1 - t);
		B.push_back(mt);
		B.push_back(t);
	}
	else if (p == 2) {
		double mt = (1 - t);
		B.push_back(mt*mt);
		B.push_back(2*mt*t);
		B.push_back(t*t);
	}
	else if (p == 3) {
		double mt = (1 - t);
		B.push_back(mt*mt*mt);
		B.push_back(3*mt*mt*t);
		B.push_back(3*mt*t*t);
		B.push_back(t*t*t);
	}
}
void set_FirstDerivativeBernstein(vector<double> &dB, int p, double t)
{
	if (p == 1) {
		dB.push_back(-1);
		dB.push_back(1);
	}
	else if (p == 2) {
		double mt = (1 - t);
		dB.push_back(-2*mt);
		dB.push_back(2*mt - 2*t);
		dB.push_back(2*t);
	}
	else if (p == 3) {
		double mt = (1 - t);
		dB.push_back(-3*mt*mt);
		dB.push_back(3*mt*mt - 6*t*mt);
		dB.push_back(6*t*mt - 3*t*t);
		dB.push_back(3*t*t);
	}
}
void set_TheSecondDerivativeBernstein(vector<double> &ddB, int p, double t)
{
	if (p == 1) {
		ddB.push_back(0);
		ddB.push_back(0);
	}
	else if (p == 2) {
		ddB.push_back(2.0);
		ddB.push_back(-4.0);
		ddB.push_back(2.0);
	}
	else if (p == 3) {
		double mt = (1 - t);
		ddB.push_back(6*mt);
		ddB.push_back(6*t - 12*mt);
		ddB.push_back(6*mt - 12*t);
		ddB.push_back(6*t);
	}
}

vector<double> set_Bernstein_mesh(const int npd, const vector<int> &p, const vector<double> &xi)
{

	vector<vector<double> > B;
	for(int i=0; i<npd; i++){
		vector<double> tmpB;
		set_Bernstein(tmpB, p[i], xi[i]);
		B.push_back(tmpB);
	}
	int total = 1;
	for (int i=0; i<npd; i++){
		total *= p[i] + 1;
	}

	vector<double> B_mesh;
	for (int i=0; i<total; i++){
		int id = i;
		double b = 1;
		for (int j=0; j<npd; j++){
			b *= B[j][id%(p[j]+1)];
			id /= p[j]+1;
		}
		B_mesh.push_back(b);
	}
	
	return B_mesh;
}
void set_dB_dxi(
	int npd, 
	vector<double> &dB_dxi1, 
	vector<double> &dB_dxi2, 
	vector<double> &dB_dxi3, 
	const vector<double> &t, 
	const vector<int> &p)
{
	vector<double> dB1, dB2, dB3;
	set_FirstDerivativeBernstein(dB1, p[0], t[0]);
	if(npd>1) set_FirstDerivativeBernstein(dB2, p[1], t[1]);	
	if(npd>2) set_FirstDerivativeBernstein(dB3, p[2], t[2]);

	vector<double> B1, B2, B3;
	set_Bernstein(B1, p[0], t[0]);
	if(npd>1) set_Bernstein(B2, p[1], t[1]);
	if(npd>2) set_Bernstein(B3, p[2], t[2]);
	if(npd==3){

		for (int i=0; i<p[2]+1; i++) {
		for (int j=0; j<p[1]+1; j++) {
		for (int k=0; k<p[0]+1; k++) {
				dB_dxi1.push_back( dB1.at(k)*  B2.at(j)*  B3.at(i) );
				dB_dxi2.push_back(  B1.at(k)* dB2.at(j)*  B3.at(i) );
				dB_dxi3.push_back(  B1.at(k)*  B2.at(j)* dB3.at(i) );
		}
		}
		}

	}else if(npd==2){

		for (int j=0; j<p[1]+1; j++) {
		for (int k=0; k<p[0]+1; k++) {
				dB_dxi1.push_back( dB1.at(k)*  B2.at(j) );
				dB_dxi2.push_back(  B1.at(k)* dB2.at(j) );
		}
		}

	}else if(npd==1){

		for (int k=0; k<p[0]+1; k++) {
				dB_dxi1.push_back( dB1.at(k) );
		}

	}
}

vector<double> set_N(const vector<double> &B, const vector<double> &C, const int nen)
{
	vector<double> N;
	N.resize(nen);
	for (int i = 0; i < nen; i++) {
		double tmp = 0.0;
		for (int j = 0; j < B.size(); j++) {
			int id = j + i*B.size();
			tmp += C[id] * B.at(j);
		}
		N[i] = tmp;
	}
	return N;
}

vector<double> CB(const vector<double> &B, const double *C, const int nen, const int nb)
{
	vector<double> CB;
	for (int i = 0; i < nen; i++) {
		double tmp = 0;
		for (int j = 0; j < nb; j++) {
			int id = j + i*nb;
			tmp += C[id] * B[j];
		}
		CB.push_back(tmp);
	}
	return CB;
}
vector<double> set_dN_dxi(const vector<double> &dB_dxi, const vector<double> &C, const int neb, const int nen)
{
	vector<double> dN_dxi;
	dN_dxi.resize(nen);
	for (int i = 0; i < nen; i++) {
		double tmp = 0.0;
		for (int j = 0; j < neb; j++) {
			int id = j + i*neb;
			tmp += C[id] * dB_dxi[j];
		}
		dN_dxi[i] = tmp;
	}
	return dN_dxi;
}
vector<double> set_nurbs(
	const vector<double> &N, 
	const double *w, 
	const int nen, 
	const int *ien, 
	const int ien_offset
)
{
	double W = 0.0;
	for (int i = 0; i < nen; i++) {
		int con = ien[i+ien_offset];
		W += w[con] * N[i];
	}
	
	vector<double> nurbs;
	nurbs.resize(nen);
	for (int i = 0; i < nen; i++) {
		double tmp = 0.0;
		int con = ien[i+ien_offset];
		tmp = w[con] * N[i]/W;
		nurbs[i] = tmp;
	}
	return nurbs;
}
vector<double> set_dnurbs(
	const vector<double> &N, 
	const vector<double> &dN, 
	const double *w, 
	const int nen, 
	const int *ien, 
	const int ien_offset
)
{
	vector<double> dnurbs(nen,0);
	
	double W = 0.0;
	for (int i = 0; i < nen; i++) {
		int con = ien[i+ien_offset];
		W += w[con] * N[i];
	}
	double dW = 0.0;
	for (int i = 0; i < nen; i++) {
		int con = ien[i+ien_offset];
		dW += w[con] * dN[i];
	}
	for (int i = 0; i < nen; i++) {
		double tmp = 0.0;
		int con = ien[i+ien_offset];
		tmp = w[con]*((dN[i]/W) - (N[i]*dW/(W*W)));
		dnurbs[i] = tmp;
	}

	return dnurbs;
}
void set_gauss_weight(double *gw, const int npd, const int gn)
{
	vector<double> w, t;
	w.resize(gn);
	t.resize(gn);
	if (gn == 1) {
		w[0] = 1.0;
	}else if (gn == 2) {
		w[0] = 0.5* 1.0;
		w[1] = 0.5* 1.0;
	}else if (gn == 3) {
		w[0] = 5.0/18.0;
		w[1] = 4.0/9.0;
		w[2] = 5.0/18.0;
	}else if (gn == 4) {
		w[0] = (18.0 - sqrt(30.0))/72.0;
		w[1] = (18.0 + sqrt(30.0))/72.0;
		w[2] = (18.0 + sqrt(30.0))/72.0;
		w[3] = (18.0 - sqrt(30.0))/72.0;
	}else{
		printf("Please check polynomial degree of Gauss quadrature\n");
		exit(0);
	}

	int pow_gn = pow(gn, npd);
	for (int i=0; i<pow_gn; i++){
		int tmp = i;
		double tgw = 1;
		for (int j=0; j<npd; j++){
			tgw *= w[tmp%gn];
			tmp /= gn;
		}
		gw[i] = tgw;
	}
}
vector<double> gauss_point(const int npd, const int gn)
{
	vector<double> w, t;
	w.resize(gn);
	t.resize(gn);
	if (gn == 1) {
		t[0] = 0.5;
	}else if (gn == 2) {
		t[0] = 0.5* (1.0 - sqrt(1.0/3.0));
		t[1] = 0.5* (1.0 + sqrt(1.0/3.0));
	}else if (gn == 3) {
		t[0] = 0.5 - 0.5*sqrt(3.0/5.0);
		t[1] = 0.5;
		t[2] = 0.5 + 0.5*sqrt(3.0/5.0);
	}else if (gn == 4) {
		t[0] = 0.5 - 0.5*sqrt((3.0 + 2*sqrt(6.0/5.0))/7);
		t[1] = 0.5 - 0.5*sqrt((3.0 - 2*sqrt(6.0/5.0))/7);
		t[2] = 0.5 + 0.5*sqrt((3.0 - 2*sqrt(6.0/5.0))/7);
		t[3] = 0.5 + 0.5*sqrt((3.0 + 2*sqrt(6.0/5.0))/7);
	}else{
		printf("Please check polynomial degree of Gauss quadrature\n");
		exit(0);
	}

	vector<double> gt;

	int pow_gn = pow(gn, npd);
	for (int i=0; i<pow_gn; i++){
		int tmp = i;
		for (int j=0; j<npd; j++){
			gt.push_back(t[tmp%gn]);
			tmp /= gn;
		}
	}

	return gt;
}
void set_ddB_ddxi(vector<double> &ddB_ddxi, double xi, double eta, int p_xi, int p_eta)
{
	vector<double> ddB_xi;
	set_TheSecondDerivativeBernstein(ddB_xi, p_xi, xi);
	vector<double> B_eta;
	set_Bernstein(B_eta, p_eta, eta);

	for (int i = 0; i < p_eta + 1; i++) {
		for (int j = 0; j < p_xi + 1; j++) {
			double tmp = 0.0;
			tmp = B_eta.at(i) * ddB_xi.at(j);
			ddB_ddxi.push_back(tmp);
		}
	}
}
void set_ddB_dxideta(vector<double> &ddB_dxideta, double xi, double eta, int p_xi, int p_eta)
{
	vector<double> dB_xi;
	set_FirstDerivativeBernstein(dB_xi, p_xi, xi);
	vector<double> dB_eta;
	set_FirstDerivativeBernstein(dB_eta, p_eta, eta);

	for (int i = 0; i < p_eta + 1; i++) {
		for (int j = 0; j < p_xi + 1; j++) {
			double tmp = 0.0;
			tmp = dB_eta.at(i)*dB_xi.at(j);
			ddB_dxideta.push_back(tmp);
		}
	}
}
void set_ddB_ddeta(vector<double> &ddB_ddeta, double xi, double eta, int p_xi, int p_eta)
{
	vector<double> B_xi;
	set_Bernstein(B_xi, p_xi, xi);
	vector<double> ddB_eta;
	set_TheSecondDerivativeBernstein(ddB_eta, p_eta, eta);

	for (int i = 0; i < p_eta + 1; i++) {
		for (int j = 0; j < p_xi + 1; j++) {
			double tmp = 0.0;
			tmp = ddB_eta.at(i)*B_xi.at(j);
			ddB_ddeta.push_back(tmp);
		}
	}
}
void set_ddN(
	vector<double> &pregamma11, vector<double> &pregamma12, vector<double> &pregamma22, 
	const int neb, const vector<double> &C, 
	const double xi, const double eta, const int p1, const int p2, const int nen)
{
	vector<double> ddB_dd1;
	vector<double> ddB_d1d2;
	vector<double> ddB_dd2;
	set_ddB_ddxi(ddB_dd1, xi, eta, p1, p2);
	set_ddB_dxideta(ddB_d1d2, xi, eta, p1, p2);
	set_ddB_ddeta(ddB_dd2, xi, eta, p1, p2);

	for (int i = 0; i < nen; i++) {
		double tmp1 = 0.0;
		double tmp2 = 0.0;
		double tmp3 = 0.0;
		for (int j = 0; j < neb; j++) {
			int id = j + i*neb;
			tmp1 += C[id] * ddB_dd1.at(j);
			tmp2 += C[id] * ddB_d1d2.at(j);
			tmp3 += C[id] * ddB_dd2.at(j);
		}
		pregamma11[i] = tmp1;
		pregamma12[i] = tmp2;
		pregamma22[i] = tmp3;
	}
}
void set_ddnurbs(
	vector<double> &ddnurbs_ddxi1, 
	vector<double> &ddnurbs_dxi1dxi2, 
	vector<double> &ddnurbs_ddxi2, 
	const vector<double> &N, 
	const vector<double> &dN_dxi1, 
	const vector<double> &dN_dxi2, 
	const vector<double> &ddN_ddxi1, 
	const vector<double> &ddN_dxi1dxi2, 
	const vector<double> &ddN_ddxi2, 
	const double *w, 
	const int nen, 
	const int *ien, 
	const int ien_offset
)
{
	double W = 0.0;
	for (int i = 0; i < nen; i++) {
		int con = ien[i+ien_offset];
		W += w[con] * N[i];
	}
	double dW_dxi1 = 0.0;
	double dW_dxi2 = 0.0;
	for (int i = 0; i < nen; i++) {
		int con = ien[i+ien_offset];
		dW_dxi1 += w[con] * dN_dxi1[i];
		dW_dxi2 += w[con] * dN_dxi2[i];
	}
	double ddW_ddxi1    = 0.0;
	double ddW_dxi1dxi2 = 0.0;
	double ddW_ddxi2    = 0.0;
	for (int i = 0; i < nen; i++) {
		int con = ien[i+ien_offset];
		ddW_ddxi1    += w[con] * ddN_ddxi1[i];
		ddW_dxi1dxi2 += w[con] * ddN_dxi1dxi2[i];
		ddW_ddxi2    += w[con] * ddN_ddxi2[i];
	}
	for (int i = 0; i < nen; i++) {
		int con = ien[i+ien_offset];
		double tmp1 = w[con] * (ddN_ddxi1[i]/W    - dN_dxi1[i]*dW_dxi1/(W*W) - dN_dxi1[i]*dW_dxi1/(W*W) + 2*N[i]*dW_dxi1*dW_dxi1/(W*W*W) - N[i]*ddW_ddxi1/(W*W));
		double tmp2 = w[con] * (ddN_dxi1dxi2[i]/W - dN_dxi1[i]*dW_dxi2/(W*W) - dN_dxi2[i]*dW_dxi1/(W*W) + 2*N[i]*dW_dxi1*dW_dxi2/(W*W*W) - N[i]*ddW_dxi1dxi2/(W*W));
		double tmp3 = w[con] * (ddN_ddxi2[i]/W    - dN_dxi2[i]*dW_dxi2/(W*W) - dN_dxi2[i]*dW_dxi2/(W*W) + 2*N[i]*dW_dxi2*dW_dxi2/(W*W*W) - N[i]*ddW_ddxi2/(W*W));

		ddnurbs_ddxi1[i]    = tmp1;
		ddnurbs_dxi1dxi2[i] = tmp2;
		ddnurbs_ddxi2[i]    = tmp3;
	}
}

void NURBS_basis(
	double *N, 
	double *dN_d1,
	double *dN_d2,
	double *dN_d3,
	double *ddN_d1d1,
	double *ddN_d1d2,
	double *ddN_d2d1,
	double *ddN_d2d2,
	const int gn,
	const int npd,
	const int nen,
	const int neb,
	const int max_npd,
	const vector<int> &p,
	const vector<double> &gt,
	const vector<double> &C,
	const int *ien,
	const int ien_offset,
	const double *weight
)
{

	int pow_gn = pow(gn, npd);
	for (int ig=0; ig<pow_gn; ig++) {

		vector<double> t;
		for (int i=0; i<npd; i++){
			t.push_back(gt[ig*npd + i]);
		}
		
		vector<double> B_     = set_Bernstein_mesh(npd, p, t);
		vector<double> N_     = set_N(B_, C, nen);
		vector<double> nurbs_ = set_nurbs(N_, weight, nen, ien, ien_offset);
		
		vector<double> dB_d1_, dB_d2_, dB_d3_;
		vector<double> dN_d1_, dN_d2_, dN_d3_;
		vector<double> dNB_d1_(nen,0), dNB_d2_(nen,0), dNB_d3_(nen,0);
	
		set_dB_dxi(npd, dB_d1_, dB_d2_, dB_d3_, t, p);
		dN_d1_  = set_dN_dxi(dB_d1_, C, neb, nen);
		dNB_d1_ = set_dnurbs(N_, dN_d1_, weight, nen, ien, ien_offset);
		if(npd>1){
			dN_d2_  = set_dN_dxi(dB_d2_, C, neb, nen);
			dNB_d2_ = set_dnurbs(N_, dN_d2_, weight, nen, ien, ien_offset);
		}
		if(npd>2){
			dN_d3_  = set_dN_dxi(dB_d3_, C, neb, nen);
			dNB_d3_ = set_dnurbs(N_, dN_d3_, weight, nen, ien, ien_offset);
		}
		
		vector<double> ddN_d1d1_(nen);
		vector<double> ddN_d2d2_(nen);
		vector<double> ddN_d1d2_(nen);
		vector<double> ddNB_d1d1_(nen);
		vector<double> ddNB_d1d2_(nen);
		vector<double> ddNB_d2d2_(nen);
		if(max_npd<3){
			set_ddN(ddN_d1d1_, ddN_d1d2_, ddN_d2d2_, neb, C, t[0], t[1],  p[0], p[1], nen);
			set_ddnurbs(ddNB_d1d1_, ddNB_d1d2_, ddNB_d2d2_, N_, dN_d1_, dN_d2_,
						ddN_d1d1_, ddN_d1d2_, ddN_d2d2_, weight, nen, ien, ien_offset);
		}

		int pow_gnmax = pow(gn, max_npd);
		for (int k = 0; k < nen; k++) {
			int id = k + nen*ig + ien_offset*pow_gnmax;
			N[id]    = nurbs_[k];
			dN_d1[id] = dNB_d1_[k];
			dN_d2[id] = dNB_d2_[k];
			dN_d3[id] = dNB_d3_[k];
			
			if(max_npd<3){
				ddN_d1d1[id] = ddNB_d1d1_[k];
				ddN_d1d2[id] = ddNB_d1d2_[k];
				ddN_d2d1[id] = ddNB_d1d2_[k];
				ddN_d2d2[id] = ddNB_d2d2_[k];			
			}
		}
	}
}

//===== Shape function for FEM =====
double ddN_line(int nen, int inode, double r)
{
	double ddN;
	if(nen==3){
		if(inode==0){
			ddN = 4;
		}else if(inode==1){
			ddN = -8;
		}else if(inode==2){
			ddN = 4;
		}else{
			printf("Please check shape function\n");
			exit(0);
		}
	}else if(nen==2){
		if(inode==0){
			ddN = 0.0;
		}else if(inode==1){
			ddN = 0.0;
		}else{
			printf("Please check shape function\n");
			exit(0);
		}
	}
	return ddN;
}
double dN_line(int nen, int inode, double r)
{
	double dN;
	if(nen==3){
		if(inode==0){
			dN = 4*r-3;//-0.5*(1-2*r);
		}else if(inode==1){
			dN = 4-8*r;//-2*r;
		}else if(inode==2){
			dN = 4*r-1;//0.5*(1+2*r);
		}else{
			printf("Please check shape function\n");
			exit(0);
		}
	}else if(nen==2){
		if(inode==0){
			dN = -1;//-0.5;
		}else if(inode==1){
			dN = 1;//0.5;
		}else{
			printf("Please check shape function\n");
			exit(0);
		}
	}
	return dN;
}
double N_line(int nen, int inode, double r)
{
	double N;
	if(nen==3){
		
		if(inode==0){
			N = (1-2*r)*(1-r);//-0.5*r*(1.0-r);
		}else if(inode==1){
			N = 4*r*(1-r);//1.0 - r*r;
		}else if(inode==2){
			N = r*(2*r-1);//0.5*r*(1.0+r);
		}else{
			printf("Please check shape function\n");
			exit(0);
		}

	}else if(nen==2){

		if(inode==0){
			N = 1-r;//0.5*(1-r);
		}else if(inode==1){
			N = r;//0.5*(1+r);
		}else{
			printf("Please check shape function\n");
			exit(0);
		}
	}
	return N;
}
vector<double> set_N_fem(int nen, int npd, const vector<int> &p, const vector<int> &num_dt, const vector<double> &t)
{
	vector<double> N(nen);

	vector<double> r(npd);
	for (int i=0; i<npd; i++){
		r[i] = t[i];//2*t[i] - 1;
	}

	int n1d = p[0] + 1; //p: uniform ( p[0]=p[1]=[2] )

	for(int i=0; i<nen; i++){
		
		vector<int> inode(npd);
		if(npd==3){
			inode[0] =  i%n1d;
			inode[1] = (i%(n1d*n1d))/n1d;
			inode[2] =  i/(n1d*n1d);
		}else if(npd==2){
			inode[0] = i%n1d;
			inode[1] = i/n1d;
		}
		
		N[i] = 1;
		for (int j=0; j<npd; j++){

			if(num_dt[j]==1){
				N[i] *= dN_line( n1d, inode[j], r[j] );
			}else if(num_dt[j]==2){
				N[i] *= ddN_line( n1d, inode[j], r[j] );	
			}else{
				N[i] *= N_line( n1d, inode[j], r[j] );
			}

		}

	}

	return N;
}

void FEM_basis(
	double *N, 
	double *dN_d1,
	double *dN_d2,
	double *dN_d3,
	double *ddN_d1d1,
	double *ddN_d1d2,
	double *ddN_d2d1,
	double *ddN_d2d2,
	const int gn,
	const int npd,
	const int nen,
	const int max_npd,
	const vector<int> &p,
	const vector<double> &gt,
	const int *ien,
	const int ien_offset
)
{
	int pow_gn = pow(gn, npd);
	for (int ig=0; ig<pow_gn; ig++) {

		vector<double> t;
		for (int i=0; i<npd; i++){
			t.push_back(gt[ig*npd + i]);
		}
		
		if(npd==3){
			vector<int> num_dt;
			
			num_dt = {0,0,0};
			vector<double> N_ = set_N_fem(nen, npd, p, num_dt, t);

			num_dt = {1,0,0};
			vector<double> dN_d1_= set_N_fem(nen, npd, p, num_dt, t);
			num_dt = {0,1,0};
			vector<double> dN_d2_= set_N_fem(nen, npd, p, num_dt, t);
			num_dt = {0,0,1};
			vector<double> dN_d3_= set_N_fem(nen, npd, p, num_dt, t);

			int pow_gnmax = pow(gn, max_npd);
			for (int k = 0; k < nen; k++) {
				int id = k + nen*ig + ien_offset*pow_gnmax;
				N[id]    = N_[k];
				dN_d1[id] = dN_d1_[k];
				dN_d2[id] = dN_d2_[k];
				dN_d3[id] = dN_d3_[k];		
			}
		
		}else if(npd==2){
			vector<int> num_dt;
			
			num_dt = {0,0};
			vector<double> N_ = set_N_fem(nen, npd, p, num_dt, t);

			num_dt = {1,0};
			vector<double> dN_d1_= set_N_fem(nen, npd, p, num_dt, t);
			num_dt = {0,1};
			vector<double> dN_d2_= set_N_fem(nen, npd, p, num_dt, t);

			num_dt = {2,0};
			vector<double> ddN_d1d1_= set_N_fem(nen, npd, p, num_dt, t);
			num_dt = {1,1};
			vector<double> ddN_d1d2_= set_N_fem(nen, npd, p, num_dt, t);
			num_dt = {0,2};
			vector<double> ddN_d2d2_= set_N_fem(nen, npd, p, num_dt, t);

			int pow_gnmax = pow(gn, max_npd);
			for (int k = 0; k < nen; k++) {
				int id = k + nen*ig + ien_offset*pow_gnmax;
				N[id]    = N_[k];
				dN_d1[id] = dN_d1_[k];
				dN_d2[id] = dN_d2_[k];
				ddN_d1d1[id] = ddN_d1d1_[k];
				ddN_d1d2[id] = ddN_d1d2_[k];
				ddN_d2d1[id] = ddN_d1d2_[k];
				ddN_d2d2[id] = ddN_d2d2_[k];
			}
		}
		
	}
}
void set_init_basis(IGA *iga, Domain *cdo, vector<ELE> &ele)
{
	int ne = iga->ne;

	#pragma omp parallel for
	for (int e = 0; e < ne; e++) {
		int nen = iga->ien_offset[e+1] - iga->ien_offset[e];
		int npd = iga->npd[e];

		vector<int> p;
		for (int i=0; i<npd; i++){
			p.push_back(ele[e].p[i]);
		}
		{//===== For Gauss quadrature =====
			int gn = iga->gn;
			int pow_gn = pow(gn, npd);
			vector<double> gt = gauss_point(npd, gn);
			
			if(cdo->cfg.nurbs){

				NURBS_basis(
					iga->gpN, 
					iga->gpdN_d1, 
					iga->gpdN_d2, 
					iga->gpdN_d3, 
					iga->gpddN_d1d1, 
					iga->gpddN_d1d2, 
					iga->gpddN_d2d1, 
					iga->gpddN_d2d2,
					iga->gn, 
					npd, 
					nen,
					ele[e].neb, 
					iga->max_npd,
					p, 
					gt, 
					ele[e].C,
					iga->ien, 
					iga->ien_offset[e],
					iga->weight
				);
			
			}else{

				FEM_basis(
					iga->gpN, 
					iga->gpdN_d1, 
					iga->gpdN_d2, 
					iga->gpdN_d3, 
					iga->gpddN_d1d1, 
					iga->gpddN_d1d2, 
					iga->gpddN_d2d1, 
					iga->gpddN_d2d2,
					iga->gn, 
					npd, 
					nen,
					iga->max_npd,
					p, 
					gt, 
					iga->ien, 
					iga->ien_offset[e]
				);

			}

		}

		{//===== For output ======

			int ndiv = iga->div+1;

			vector<double> outt;
			vector<double> t;
			for (int i=0; i<ndiv; i++){
				t.push_back(static_cast<double>(i)/static_cast<double>(ndiv-1));
			}
			int pow_on = pow(ndiv, npd);
			for (int id=0; id<pow_on; id++){
				int tmp = id;
				for (int ip=0; ip<npd; ip++){
					outt.push_back(t[tmp%ndiv]);
					tmp /= ndiv;
				}
			}

			if(cdo->cfg.nurbs){

				NURBS_basis(
					iga->opN,
					iga->opdN_d1,
					iga->opdN_d2,
					iga->opdN_d3,
					iga->opddN_d1d1, 
					iga->opddN_d1d2, 
					iga->opddN_d2d1, 
					iga->opddN_d2d2,
					ndiv, 
					npd, 
					nen, 
					ele[e].neb, 
					iga->max_npd,
					p, 
					outt, 
					ele[e].C, 
					iga->ien, 
					iga->ien_offset[e],
					iga->weight
				);
			}else{

				FEM_basis(
					iga->opN, 
					iga->opdN_d1, 
					iga->opdN_d2, 
					iga->opdN_d3, 
					iga->opddN_d1d1, 
					iga->opddN_d1d2, 
					iga->opddN_d2d1, 
					iga->opddN_d2d2,
					ndiv, 
					npd, 
					nen,
					iga->max_npd,
					p, 
					outt, 
					iga->ien, 
					iga->ien_offset[e]
				);
			}
		}
	}
}
int set_NeighNode(int *ien, int *ien_offset, vector< vector<int> > &neigh_node, int num_node, int num_ele)
{

	for (int ie = 0; ie < num_ele; ie++) {
		int nen = ien_offset[ie+1] - ien_offset[ie];
		for (int i = 0; i < nen; i++) {
			neigh_node.at(ien[ien_offset[ie] + i]).push_back(ien[ien_offset[ie] + i]);
			for (int j = 1; j < nen; j++) {
				neigh_node.at(ien[ien_offset[ie] + i]).push_back(ien[ien_offset[ie] + (i + j)%nen]);
			}
		}
	}
	
	int cnt = 0;
	for (int i = 0; i < num_node; i++) {
		sort(neigh_node.at(i).begin(), neigh_node.at(i).end());
		neigh_node.at(i).erase(unique(neigh_node.at(i).begin(), neigh_node.at(i).end()), neigh_node.at(i).end());
		cnt += (neigh_node.at(i).size());
	}
	
	return cnt;
}
void init_csr3d(int *row_ptr, int *col_idx, vector< vector<int> > &neigh_node, int num_row, int num_node)
{
	int nrow = 0;
	for (int ixyz=0; ixyz<3; ixyz++) {
		for (int i = 0; i < num_node; i++) {
			row_ptr[i + ixyz*num_node] = nrow;
			nrow += 3*neigh_node.at(i).size();
		}
	}
	row_ptr[3*num_node] = nrow;

	int cnt = 0;
	for (int ixyz=0; ixyz<3; ixyz++) {
		for (int i = 0; i < num_node; i++) {
			int num_nn = neigh_node.at(i).size();

			for (int jxyz=0; jxyz<3; jxyz++){
			for (int j=0; j<num_nn; j++) {
				col_idx[cnt] = neigh_node.at(i).at(j) + jxyz*num_node;
				cnt++;
			}
			}
		}
	}
}

void matrix_init(IGA *iga)
{
	vector< vector<int> > neigh_node;
	neigh_node.resize(iga->nn);
	int num_neighnode_all = set_NeighNode(iga->ien, iga->ien_offset, neigh_node, iga->nn, iga->ne);
	
	iga->csr.num_row = iga->nn*3;
	iga->csr.nnz = 3*3*num_neighnode_all;
	MallocUnified_CSR(iga);

	init_csr3d(iga->csr.row_ptr, iga->csr.col_idx, neigh_node, iga->csr.num_row, iga->nn);
}

int calc_nenmax(int ne, int *ien_offset)
{
	int nen1, nen2;
	nen2 = 0;
	for (int e = 0; e < ne; e++) {
		nen1 = ien_offset[e+1] - ien_offset[e];
		nen2 = MAX(nen1, nen2);
	}
	return nen2;
}
void set_boundary_condition(IGA *iga, int max_time)
{
	double NearZero = 1e-4;
	vector<int>    pos_D, pos_N;
	vector<double> val_D, val_N;

    for(int i=0; i<iga->nn; i++){
        // double x = iga->Xcp[i+0*iga->nn];
        // double y = iga->Xcp[i+1*iga->nn];
        double z = iga->Xcp[i+2*iga->nn];

        //============= Dirichlet boundary condition =============
        if( fabs(z-1.0) < NearZero ){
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
        MallocManaged(&iga->bc.val_dir_old, nbc_D);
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
        MallocManaged(&iga->bc.val_neu_old, nbc_N);
		MallocManaged(&iga->bc.dval_neu, nbc_N);
		for (int i=0; i<nbc_N; i++){
			iga->bc.pos_neu[i]  = pos_N.at(i);
			iga->bc.val_neu[i]  = 0.0;
			iga->bc.dval_neu[i] = val_N.at(i)/static_cast<double>(max_time);
		}
	}

}

void set_growth_condition(IGA *iga,int max_time)
{
    for(int i=0;i<3*iga->nn; i++){
        iga->Fg[i] = 1.0;
    }
    *iga->Fg_axial  = 1.0;
    *iga->Fg_circle = 1.0;
}
void IGA_init (Domain *cdo, IGA *iga)
{
	iga->gn   = GN;
	iga->div  = DIV;
	read_cfg(cdo->cfg);

	iga->nn      = cdo->cfg.nn;
	iga->ne      = cdo->cfg.ne;
	iga->nsd     = cdo->cfg.nsd;
	iga->max_npd = cdo->cfg.max_npd;

	//===== Malloc Host =============================================
	read_nien_nenmax(iga->nien, iga->nen_max, iga->ne, cdo->cfg);
	MallocUnified_IGA(iga);

     iga->fg_constracted = 1;
     iga->stepEnd = 1;
     iga->updateFg = 1;
     iga->flag_steady_check = 1;
     iga->flag_steady = 1;

     //========set longitudinal goal ==============
     iga->logitudinal_goal[0]  = 1.1;
     iga->logitudinal_goal[1]  = 1.2;
     iga->logitudinal_goal[2]  = 1.3;
     iga->logitudinal_goal[3]  = 1.4;
     iga->logitudinal_goal[4]  = 1.5;
     iga->logitudinal_goal[5]  = 1.6;
     iga->logitudinal_goal[6]  = 1.7;
     iga->logitudinal_goal[7]  = 1.8;
     iga->logitudinal_goal[8]  = 1.9;
     iga->logitudinal_goal[9]  = 2.0;
     iga->logitudinal_goal[10] = 2.5;
     iga->logitudinal_goal[11] = 3.0;

     //========set circuler goal ==============
     iga->circuler_goal[0]     = 1.0;
     iga->circuler_goal[1]     = 1.0;
     iga->circuler_goal[2]     = 1.0;
     iga->circuler_goal[3]     = 1.0;
     iga->circuler_goal[4]     = 1.0;
     iga->circuler_goal[5]     = 1.0;
     iga->circuler_goal[6]     = 1.0;
     iga->circuler_goal[7]     = 1.0;
     iga->circuler_goal[8]     = 1.0;
     iga->circuler_goal[9]     = 1.0;
     iga->circuler_goal[10]    = 1.0;
     iga->circuler_goal[11]    = 1.0;


    *iga->steady_diff = -1;

    *iga->axial_goal = iga->logitudinal_goal[0];
    *iga->circle_goal = iga->circuler_goal[0];

    for(int i=0; i<NUM_GOAL; i++){
        if(i==0){
            iga->logitudinal_check [0] = 1;
            iga->circuler_check[0] = 1;
        }

        else{
            iga->logitudinal_check [i] = 0;
            iga->circuler_check[i] = 0;
        }
    }

	//===== Read input =========================================
	vector<ELE> ele; ele.resize(iga->ne);
	read_p(ele, iga->npd, iga->ne, iga->nsd, iga->max_npd, cdo->cfg);
	read_ien(iga->ien, cdo->cfg);
	read_ienoffset(iga->ien_offset, iga->ne, cdo->cfg);
	if(cdo->cfg.nurbs){
		read_w(iga->weight, iga->nn, cdo->cfg);
		read_c(ele, iga->ne, iga->ien_offset, cdo->cfg);
	}
	read_cp(iga->Xcp, iga->nn, iga->nsd, cdo->cfg);

	//===== Set CSR data & basis funciton ==============
	matrix_init(iga);
	set_init_basis(iga, cdo, ele);
	set_gauss_weight(iga->gw_volume , 3, iga->gn);
    

    //===== set center position =========================
    // initializeSliceLabels(iga);
	//===== Set Condition ==============================
    set_boundary_condition(iga, cdo->itermax);

    set_growth_condition(iga,cdo->itermax);

	cudaDeviceSynchronize();

}

void Initialize (Domain *cdo, IGA *iga)
{
	cdo->endtime = ENDTIME;
	cdo->dt      = DT;
	cdo->itermax = cdo->endtime/cdo->dt;
	cdo->output_interval = OUTPUT_INTERVAL;
	cdo->iter    = 0;
	cdo->time    = 0;
    cdo->old_time =0;

	IGA_init(cdo, iga);
}
