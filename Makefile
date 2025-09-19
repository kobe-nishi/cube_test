CC = g++
PROG = run
VPATH = src include obj

INCLUDE = mydef.h malloc.h mymalloc.h etc.h init.h output.h fem.h move.h
INCLUDE += bicgstab.h atomic_add_double.h params.h 

CUDA_PATH = /usr/local/cuda
CUDA_SDK_PATH = ${CUDA_PATH}/samples
CUDA_INCLUDE_PATH = ${CUDA_PATH}/include

NVCC = ${CUDA_PATH}/bin/nvcc
ARCH = sm_60

OBJS = main.o etc.o malloc.o init.o output.o fem.o move.o
OBJS += bicgstab.o cusolver.o
OBJSDIR := ${addprefix obj/, ${OBJS}}

CFLAGS = -O3 -lm -I include -lcublas -lcusparse -lcusolver
CFLAGS += -std=c++20 -Xcompiler -fopenmp

LDFLAGS = ${CFLAGS}
LDFLAGS += -arch ${ARCH}
LDFLAGS += -L${CUDA_PATH}/lib64
LDFLAGS += -lcudart -lstdc++

NFLAG += ${CFLAGS} -I${CUDA_SDK_PATH}/common/inc
NFLAG += -I${CUDA_INCLUDE_PATH}
NFLAG += -arch ${ARCH}
NFLAG += -dc

# NFLAG += -w
#NFLAG +=  --ptxas-options=-v

# Debug option
# NFLAG += -g
# NFLAG += -G 

all : ${PROG}

${PROG} : ${OBJS} ${INCLUDE}
	${NVCC} -o $@ ${OBJSDIR} ${LDFLAGS}

%.o : %.c
	${CC} -c ${CFLAGS} $< -o ./obj/$@

%.o : %.cu
	${NVCC} -c ${NFLAG} $<  -o ./obj/$@
#	${NVCC} -c ${NFLAG} -ptx $< $@
	
clean :
	${RM} -f ${PROG} ${OBJSDIR} *.o core *.ptx ./log/*

clean-all :
	${RM} -f ${PROG} ${OBJSDIR} *.o *.ptx core ./log/* ./results/*/*

${OBJS}:${INCLUDE}
