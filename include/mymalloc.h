#pragma once

#include "mydef.h"
#include "malloc.h"

void MemcpyDtoH_IGA (IGA *iga, IGA *iga_host);
void MemcpyHtoD_IGA (IGA *iga, IGA *iga_host);

void MallocUnified_IGA (IGA *iga);
void MallocUnified_CSR (IGA *iga);
void MallocHost_IGA (IGA *iga);
void MallocDevice_IGA (IGA *iga);

void MallocHost_CSR (IGA *iga);
void MallocDevice_CSR (IGA *iga);
