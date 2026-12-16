"""Minimal-change SE(2)+height fitting of explicitly declared relationships.

Sizes, structural poses and unknown headings are preserved. Descendants are
evaluated in their parent's moving frame; an unconstrained descendant has no
independent degrees of freedom. No name-based rules, stochastic search, axis
swapping, orthogonal-room prior, or arbitrary all-pairs collision separation.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def wrap(a):
    return (a+math.pi)%(2*math.pi)-math.pi


def rotation(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s],[s,c]])


def solve(request):
    from .refinement import wall_planes
    nodes={r.instance_id:r for r in request.estimates};ids=list(nodes)
    classes={i:(n.structural_role or n.support_class) for i,n in nodes.items()}
    for e in request.edges:
        if e.relation in ('on','supported_by','on_top_of') and not nodes[e.subject].structural_role and classes[e.subject] in ('floor','wall','ceiling'):
            classes[e.subject]='on'
    structural={i for i in ids if classes[i] in ('floor','wall','ceiling')}
    fixed=structural|set(request.fixed_ids)
    if not fixed.issubset(nodes):raise ValueError('Unknown fixed ID')
    parents=dict(request.parents);limitations=[]
    if any(i not in nodes or p not in nodes or i==p for i,p in parents.items()):raise ValueError('Invalid parent ID')
    # A unique support/attachment declares transport, not the location of a
    # contact surface. In particular it does NOT snap a seat to a bbox top.
    transport={'inside','contained_in','mounted_on','hang','hangs_on','hangs_from','hanging_from','attached_to'}
    def ancestors(i):
        seen=set()
        while i in parents:
            i=parents[i]
            if i in seen:raise ValueError('Cyclic parent/support graph')
            seen.add(i)
        return seen
    for i in ids:ancestors(i)
    for i in ids:
        if i in structural:continue
        targets={e.target for e in request.edges if e.subject==i and e.relation in transport and e.confidence>=.5}
        if i not in parents and len(targets)==1:
            p=next(iter(targets))
            if i not in ancestors(p):parents[i]=p
            else:limitations.append('Conflicting cyclic support not adopted: '+i+' -> '+p)
        elif i in parents:
            # More immediate attachment beneath an already declared ancestor.
            deeper=[p for p in targets if p!=parents[i] and parents[i] in ancestors(p)]
            if len(deeper)==1 and i not in ancestors(deeper[0]):parents[i]=deeper[0]
        elif len(targets)>1:
            limitations.append('Multiple support parents; no rigid transport inferred: '+i)
    for i in ids:ancestors(i)
    wall_rows,wall_limits=wall_planes(request.estimates,request.walls,classes);limitations+=wall_limits
    walls={w['instance_id']:w for w in wall_rows}
    initial={i:np.array([*n.position_xyz,math.radians(n.yaw_deg or 0.)],dtype=float) for i,n in nodes.items()}
    local={}
    for i in ids:
        q=initial[i].copy()
        if i in parents:
            p=initial[parents[i]];q[:2]=rotation(-p[3])@(q[:2]-p[:2]);q[2]-=p[2];q[3]=wrap(q[3]-p[3])
        local[i]=q
    constraints=[];effective=[];evaluations=[];wall_audits=[]
    def add(edge,kind,func,involved,tolerance=.005,unit='m'):
        constraints.append((edge,kind,func,set(involved),tolerance,unit))
    def extent(i,theta,n):
        if nodes[i].yaw_deg is None:return None
        axes=rotation(theta);size=nodes[i].size_wdh
        return .5*(size[0]*abs(np.dot(axes[:,0],n))+size[1]*abs(np.dot(axes[:,1],n)))
    def wall_for(i,seen=None):
        if i in walls:return i
        seen=set() if seen is None else seen
        if i in seen:return None
        seen=seen|{i}
        found={w for e in request.edges if e.subject==i and e.relation in ('mounted_on','hang','hangs_on','hangs_from','hanging_from','attached_to') if (w:=wall_for(e.target,seen))}
        return next(iter(found)) if len(found)==1 else None
    for e in request.edges:
        row=e.model_dump();s,t=e.subject,e.target;rel=e.relation
        if s==t:raise ValueError('Self relation is invalid')
        if e.confidence<.5:
            limitations.append('Low-confidence relation not enforced: '+s+' '+rel+' '+t);continue
        alias={'on_top_of':'on','contained_in':'inside','facing':'faces','towards':'faces','faces_towards':'faces','faces_toward':'faces','toward':'faces',
               'mounted_on':'hang','hangs_on':'hang','hangs_from':'hanging_from'}
        rel=alias.get(rel,rel)
        if rel=='attached_to':
            if t in walls:rel='against'
            else:
                limitations.append('Ambiguous attachment, not projected: '+s+' -> '+t);continue
        row['relation']=rel;start=len(constraints)
        if rel in ('hang','against','hanging_from'):
            wall_id=wall_for(t)
            if wall_id is None:
                limitations.append('Missing reliable mounting plane: '+s+' -> '+t);continue
            w=walls[wall_id];normal=np.array(w['inward_normal'][:2]);point=np.array(w['point'][:2])
            direct=t in walls
            if nodes[s].yaw_deg is not None:
                if rel in ('hang','hanging_from'):
                    # Align actual short local axis to the wall normal. Keep
                    # W/D unchanged; the two 180-degree signs remain ambiguous.
                    axis=0 if nodes[s].size_wdh[0]<nodes[s].size_wdh[1] else 1
                    base=math.atan2(normal[1],normal[0])-axis*math.pi/2
                    target=initial[s][3]+((base-initial[s][3]+math.pi/2)%math.pi-math.pi/2)
                    add(row,'mount_plane_alignment',lambda p,s=s,target=target:[wrap(p[s][3]-target)],{s},math.radians(.5),'rad')
                    limitations.append('Mounting-plane alignment does not certify semantic front: '+s)
                aligned=rel in ('hang','hanging_from')
                def contact(p,s=s,normal=normal,point=point,direct=direct,aligned=aligned):
                    # Under the mounting-plane alignment equation the normal
                    # half-extent is exactly the thin-axis half-size. Eliminate
                    # that redundant angular dependency; audit the actual OBB
                    # afterwards rather than letting a |sin| cusp stall fitting.
                    half=min(nodes[s].size_wdh[:2])/2 if aligned else extent(s,p[s][3],normal)
                    gap=np.dot(p[s][:2]-point,normal)-half
                    return [gap if direct else min(gap,0.)]
                add(row,'wall_contact' if direct else 'wall_nonpenetration',contact,{s},.001)
                wall_audits.append((row,s,normal,point,direct))
            else:limitations.append('Unknown yaw; mounting footprint not invented: '+s)
        elif rel in ('on','supported_by'):
            top=None if e.support_z is None else e.support_z-initial[t][2]
            if top is None and (classes[t]=='floor' or e.support_surface in ('top','host_top')):
                top=nodes[t].size_wdh[2]  # relative to moving target bottom
            if top is not None:
                add(row,'support_height',lambda p,s=s,t=t,top=top:[p[s][2]-p[t][2]-top],{s,t})
            else:
                limitations.append('Support surface unknown; preserved local height, not bbox top: '+s+' -> '+t)
                offset=initial[s][2]-initial[t][2]
                prior={**row,'measurement_source':'initial_relative_height_not_measured_contact'}
                add(prior,'support_offset_preservation',lambda p,s=s,t=t,offset=offset:[p[s][2]-p[t][2]-offset],{s,t})
            # A support assertion requires some projected overlap, not complete
            # containment or a new minimum gap between furniture.
            if nodes[s].yaw_deg is not None and nodes[t].yaw_deg is not None:
                def overlap(p,s=s,t=t):
                    axes=rotation(p[t][3]);d=axes.T@(p[s][:2]-p[t][:2])
                    return [max(abs(d[k])-nodes[t].size_wdh[k]/2-extent(s,p[s][3],axes[:,k]),0.) for k in range(2)]
                add(row,'support_overlap',overlap,{s,t})
        elif rel=='inside':
            def inside(p,s=s,t=t,containment=e.containment):
                axes=rotation(p[t][3]);d=axes.T@(p[s][:2]-p[t][:2]);res=[]
                if nodes[s].yaw_deg is not None and nodes[t].yaw_deg is not None:
                    for k in range(2):res.append(max(abs(d[k])+extent(s,p[s][3],axes[:,k])-nodes[t].size_wdh[k]/2,0.))
                if containment=='full':
                    res.extend([max(p[t][2]-p[s][2],0.),max(p[s][2]+nodes[s].size_wdh[2]-p[t][2]-nodes[t].size_wdh[2],0.)])
                return res or [0.]
            add(row,'containment',inside,{s,t})
        elif rel=='faces':
            if nodes[s].yaw_deg is None:
                limitations.append('Unknown semantic heading, facing not invented: '+s);continue
            if np.linalg.norm(initial[t][:2]-initial[s][:2])<1e-6:
                limitations.append('Coincident facing target; no direction inferred: '+s);continue
            cone=math.radians(request.facing_tolerance_deg if e.angular_tolerance_deg is None else e.angular_tolerance_deg)
            row['angular_tolerance_deg']=math.degrees(cone)
            def facing(p,s=s,t=t,cone=cone):
                d=p[t][:2]-p[s][:2]
                err=wrap(p[s][3]-math.atan2(-d[0],d[1]))
                return [math.copysign(max(abs(err)-cone,0.),err)]
            add(row,'semantic_facing',facing,{s,t},math.radians(.5),'rad')
        elif rel in ('left_of','right_of','in_front_of','behind','above','below'):
            if e.frame not in ('unspecified','horizontal_camera','camera_depth','world_horizontal') and rel not in ('above','below'):
                limitations.append('Unsupported directional frame: '+s+' '+rel+' '+e.frame);continue
            axis=0 if rel in ('left_of','right_of') else 2 if rel in ('above','below') else 1
            sign=1 if rel in ('left_of','in_front_of','above') else -1
            add(row,'centre_order',lambda p,s=s,t=t,axis=axis,sign=sign:[max(-sign*(p[s][axis]-p[t][axis]),0.)],{s,t})
        else:limitations.append('Unsupported or under-specified relation: '+rel)
        if len(constraints)>start:effective.append(row)
    # Declared row/column = collinearity along its supplied axis, or the line
    # already evidenced by its initial centres. No new spacing or yaw rule.
    for group in request.groups:
        members=[i for i in group.get('members',[]) if i in nodes]
        if group.get('kind',group.get('type')) not in ('row','column') or len(members)<2:
            limitations.append('Group retained without additional placement rule: '+str(group.get('kind',group.get('type','unknown'))));continue
        points=np.array([initial[i][:2] for i in members]);_,sing,v=np.linalg.svd(points-points.mean(0),full_matrices=False)
        if sing[0]<1e-8:continue
        axis=np.asarray(group.get('axis_xy',v[0]),dtype=float)
        if axis.shape!=(2,) or np.linalg.norm(axis)<1e-8:raise ValueError('Group axis_xy must be a nonzero 2D vector')
        normal=np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
        common=set.intersection(*(ancestors(i) for i in members))
        basis=max(common,key=lambda i:len(ancestors(i))) if common and 'axis_xy' not in group else None
        local_normal=rotation(-initial[basis][3])@normal if basis else normal
        def row_alignment(p,ms=members,n=local_normal,basis=basis):
            world_normal=rotation(p[basis][3])@n if basis else n
            return [np.dot(p[i][:2]-p[ms[0]][:2],world_normal) for i in ms[1:]]
        add({'group':members,'transport_basis':basis},'group_collinearity',row_alignment,set(members)|({basis} if basis else set()))
    active=set().union(*(c[3] for c in constraints)) if constraints else set()
    heading_active={c[0]['subject'] for c in constraints if c[1] in ('mount_plane_alignment','semantic_facing')}
    variables={};cursor=0
    for i in ids:
        if i not in active or i in fixed:continue
        # Position plus known heading; all other descendants follow exactly.
        n=4 if nodes[i].yaw_deg is not None and i in heading_active else 3
        variables[i]=slice(cursor,cursor+n);cursor+=n
    def poses(x):
        cache={}
        def visit(i):
            if i in cache:return cache[i]
            if i in fixed:
                cache[i]=initial[i].copy();return cache[i]
            q=local[i].copy()
            if i in variables:
                d=x[variables[i]];q[:len(d)]+=d
            if i in parents:
                p=visit(parents[i]);q[:2]=p[:2]+rotation(p[3])@q[:2];q[2]+=p[2];q[3]+=p[3]
            cache[i]=q;return q
        for i in ids:visit(i)
        return cache
    x0=np.zeros(cursor);scale=np.ones(cursor);lo=np.zeros(cursor);hi=np.zeros(cursor)
    for i,sl in variables.items():
        n=sl.stop-sl.start;scale[sl]=math.sqrt(.25+.75*nodes[i].confidence)/.05
        lo[sl]=-request.max_axis_shift_m;hi[sl]=request.max_axis_shift_m
        if n==4:
            scale[sl.stop-1]=math.sqrt(.25+.75*nodes[i].confidence)/(math.pi/2)
            lo[sl.stop-1]=-math.radians(request.max_yaw_change_deg);hi[sl.stop-1]=-lo[sl.stop-1]
    # Start angular constraints on their nearest branch to avoid a wrap
    # discontinuity exactly at 180 degrees. This is analytic initialization.
    for row,kind,fn,involved,tol,unit in constraints:
        if kind not in ('mount_plane_alignment','semantic_facing'):continue
        s=row['subject']
        if s in variables and variables[s].stop-variables[s].start==4:
            idx=variables[s].stop-1;x0[idx]=np.clip(x0[idx]-float(fn(poses(x0))[0]),lo[idx]+1e-8,hi[idx]-1e-8)
    lengths=[len(c[2](poses(x0))) for c in constraints]
    def fun(x):
        from native3d.runtime.execution import check_deadline
        check_deadline()
        p=poses(x);chunks=[x*scale]
        for row,kind,f,involved,tol,unit in constraints:
            chunks.append(np.asarray(f(p))*math.sqrt(row.get('confidence',1))/tol)
        return np.concatenate(chunks)
    if cursor:
        pattern=lil_matrix((cursor+sum(lengths),cursor),dtype=int);pattern[:cursor,:cursor]=np.eye(cursor,dtype=int);offset=cursor
        for c,length in zip(constraints,lengths):
            for i in c[3]:
                for dep in {i}|ancestors(i):
                    if dep in variables:pattern[offset:offset+length,variables[dep]]=1
            offset+=length
        # Symmetric derivatives avoid inventing a rotation gradient at the
        # |sin(theta)| cusp of an axis-aligned box's support function.
        fit=least_squares(fun,x0,bounds=(lo,hi),jac='3-point',jac_sparsity=pattern.tocsr(),max_nfev=160,ftol=1e-9,xtol=1e-9,gtol=1e-7)
        x=fit.x;converged=bool(fit.success);message=str(fit.message)
    else:x=x0;converged=True;message='No movable constrained variables'
    p=poses(x);before=poses(np.zeros(cursor));output=[];changes=[]
    for i,n in nodes.items():
        yaw=None if n.yaw_deg is None else math.degrees(p[i][3])
        if yaw is not None:yaw=n.yaw_deg+math.degrees(wrap(p[i][3]-initial[i][3]))
        output.append({'instance_id':i,'position_xyz':p[i][:3].tolist(),'size_wdh':list(n.size_wdh),
                       'yaw_deg':yaw,'confidence':n.confidence,'support_class':classes[i]})
        changes.append({'instance_id':i,'delta_xyz':(p[i][:3]-initial[i][:3]).tolist(),
                        'delta_yaw_deg':None if yaw is None else math.degrees(wrap(p[i][3]-initial[i][3])),
                        'parent_id':parents.get(i),'local_delta':x[variables[i]].tolist() if i in variables else [0.,0.,0.,0.]})
    for row,kind,f,involved,tol,unit in constraints:
        pre=max((abs(float(v)) for v in f(before)),default=0);post=max((abs(float(v)) for v in f(p)),default=0)
        evaluations.append({'edge':row,'kind':kind,'before':pre,'after':post,'tolerance':tol,'unit':unit,'satisfied':post<=tol})
    for row,s,normal,point,direct in wall_audits:
        def actual(q):
            gap=float(np.dot(q[s][:2]-point,normal)-extent(s,q[s][3],normal))
            return abs(gap) if direct else max(-gap,0.)
        post=actual(p)
        evaluations.append({'edge':row,'kind':'actual_wall_footprint','before':actual(before),'after':post,
                            'tolerance':.001,'unit':'m','satisfied':post<=.001})
    unsatisfied=[v for v in evaluations if not v['satisfied']]
    if not converged:limitations.append('Optimizer did not converge: '+message)
    if unsatisfied:limitations.append('Some relationships remain unsatisfied within the movement bounds; inspect diagnostics, not an automatic pass.')
    return {'coordinate_frame':request.coordinate_frame,'frame_note':'Camera horizontal frame, +X image-left, +Y toward camera, Z up; bottom centres, metres/degrees.',
            'solver':'minimal_change_hierarchy_v1','raw_estimates':[n.model_dump() for n in request.estimates],
            'refined_estimates':output,'changes':changes,'energy':{'before':float(np.dot(fun(np.zeros(cursor)),fun(np.zeros(cursor)))),
              'after':float(np.dot(fun(x),fun(x))),'local_pose_prior':float(np.dot(x*scale,x*scale))},
            'normalized_support_classes':classes,'wall_planes':wall_rows,'effective_edges':effective,
            'parent_map':parents,'constraint_diagnostics':evaluations,'limitations':list(dict.fromkeys(limitations)),
            'coverage_note':'Completion describes numerical fitting of supported constraints, not complete scene-graph verification; unknown contact surfaces and unsupported relations remain disclosed.',
            'status':'completed' if converged and not unsatisfied else 'partial',
            'optimizer':{'converged':converged,'message':message,'evaluations':int(fit.nfev) if cursor else 0},
            'optimizer_settings':{'position_prior_sigma_m':.05,'local_yaw_prior_sigma_deg':90.,
                                  'max_own_axis_shift_m':request.max_axis_shift_m,'max_own_yaw_change_deg':request.max_yaw_change_deg,
                                  'relation_position_tolerance_m':.005,'mount_contact_tolerance_m':.001,'angle_residual_tolerance_deg':.5,
                                  'facing_tolerance_deg':request.facing_tolerance_deg},
            'note':'Candidate only. Sizes/structural anchors/unknown headings preserved. No camera changes, no mesh-front certification, no room-angle prior, no bbox-top snap for unknown support surfaces.'}
