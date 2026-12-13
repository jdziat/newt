#include "../tools/server/ltx2-lora-contract.h"
#include <cassert>
int main(){ltx2_lora_meta b{"b","e","v","ltx2.5","video/audio",1,1,{"a"}};auto m=b;std::string e;assert(ltx2_validate_lora(m,b,1,e));m.architecture="krea";assert(!ltx2_validate_lora(m,b,1,e));}
