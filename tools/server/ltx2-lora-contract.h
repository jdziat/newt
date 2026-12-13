#pragma once
#include <string>
#include <set>
struct ltx2_lora_meta { std::string base_hash,encoder_hash,vae_hash,architecture,modality; int rank=0; float alpha=0; std::set<std::string> targets; };
inline bool ltx2_validate_lora(const ltx2_lora_meta&m,const ltx2_lora_meta&b,float scale,std::string&e){if(m.architecture!="ltx2.5"||m.modality!="video/audio"){e="incompatible architecture or modality";return false;}if(m.base_hash!=b.base_hash||m.encoder_hash!=b.encoder_hash||m.vae_hash!=b.vae_hash){e="provenance mismatch";return false;}if(m.rank<=0||m.alpha<=0||scale<0){e="rank and alpha must be positive; scale cannot be negative";return false;}if(m.targets.empty()){e="no target modules";return false;}for(auto&t:b.targets)if(!m.targets.count(t)){e="partial target coverage";return false;}return true;}
