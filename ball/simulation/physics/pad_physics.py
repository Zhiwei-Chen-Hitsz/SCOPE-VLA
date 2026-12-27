"""I/J: contact-only intervention. No access to policy, episode IDs or outcome."""
from pathlib import Path
import json,numpy as np
def setup(s,X,U,folder):
 p=json.loads((folder/'contact.json').read_text())
 assert folder.name in ('K','L','N','X') and p['variant']==folder.name
 pads=[x for x in s.Traverse() if '/SiliconeC' in str(x.GetPath()) and x.HasAPI(U.CollisionAPI)]
 assert len(pads)==12
 radius=p['patch_radius_m']
 for prim in pads:
  api=X.PhysxCollisionAPI.Apply(prim)
  api.CreateTorsionalPatchRadiusAttr().Set(radius)
  api.CreateMinTorsionalPatchRadiusAttr().Set(radius)
  assert np.isclose(api.GetTorsionalPatchRadiusAttr().Get(),radius)
  assert np.isclose(api.GetMinTorsionalPatchRadiusAttr().Get(),radius)
 if p['compliant']:
  mat=X.PhysxMaterialAPI.Apply(s.GetPrimAtPath('/World/Pad'))
  mat.CreateCompliantContactStiffnessAttr().Set(p['spring_N_m'])
  mat.CreateCompliantContactDampingAttr().Set(p['damper_Ns_m'])
  assert np.isclose(mat.GetCompliantContactStiffnessAttr().Get(),p['spring_N_m'])
  assert np.isclose(mat.GetCompliantContactDampingAttr().Get(),p['damper_Ns_m'])
 print('CONTACT_ONLY',folder.name,len(pads),p,flush=True)
