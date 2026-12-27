"""Y gripper: one independent displacement, one rigid PhysX gear, distributed finger drives."""
import numpy as np
def attach(stage,physx,U):
    fingers=[]
    for name in ['gripper_joint1','gripper_joint2']:
        p,=[x for x in stage.Traverse() if x.GetName()==name and x.IsA(U.PrismaticJoint)]
        assert not any('Mimic' in s for s in p.GetAppliedSchemas())
        assert U.DriveAPI.Get(p,'linear').GetMaxForceAttr().Get()==8.
        fingers.append(p)
    left,right=fingers
    # The PhysX mimic relation is q_right + gearing*q_left + offset = 0.
    # Only the follower gets this API. Overwrite dormant URDF fields explicitly.
    gear=physx.PhysxMimicJointAPI.Apply(right,'rotZ')
    gear.GetReferenceJointRel().SetTargets([left.GetPath()])
    gear.GetReferenceJointAxisAttr().Set('rotZ')
    gear.GetGearingAttr().Set(1.0)
    gear.GetOffsetAttr().Set(0.0)
    for key in ('naturalFrequency','dampingRatio'):
        attr=right.GetAttribute('physxMimicJoint:rotZ:'+key)
        if attr:attr.Clear()
    assert gear.GetReferenceJointRel().GetTargets()==[left.GetPath()]
    assert gear.GetGearingAttr().Get()==1 and gear.GetOffsetAttr().Get()==0
    print('RIGID_GEAR',left.GetPath(),right.GetPath(),gear.GetGearingAttr().Get(),flush=True)

def drive(target):
    # Physical actuators share one scalar command. Preserve the two 8 N
    # force limits, K and D. The solver (not Python) constrains actual motion.
    u=target.copy()
    half_gap=target[7]
    u[7],u[8]=half_gap,-half_gap
    assert np.array_equal(u,target)
    return u
