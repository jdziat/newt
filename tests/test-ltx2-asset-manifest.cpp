#include "../tools/server/ltx2-asset-manifest.h"
#include <cassert>
int main(){ ltx2_asset_manifest m{"b","e","v",{{"i","h","u",ltx2_asset_role::reference_image,-1,-1}}}; std::string e; assert(ltx2_validate_asset_manifest(m,e)); m.assets.push_back({"f","h","u",ltx2_asset_role::conditioning_frame,-1,-1}); assert(!ltx2_validate_asset_manifest(m,e)); return 0; }
