"""Small LLM output contract: attachment tree, node graph and node layout only."""
from __future__ import annotations
import copy
import math


def asset_index(assets):
    """Flatten identities for accounting only; never infer extra relations/poses."""
    index={}
    def visit(group,parent=None):
        if not isinstance(group,dict):raise ValueError('assets/attached must be ID-keyed dictionaries')
        for iid,asset in group.items():
            if not isinstance(iid,str) or not iid.strip():raise ValueError('Asset ID must be a nonempty string')
            if iid in index:raise ValueError(f'Duplicate asset ID: {iid}')
            if isinstance(asset,str):description=asset;attached={}
            elif isinstance(asset,dict):
                if set(asset)-{'description','attached'}:raise ValueError(f'assets/{iid}: use description and optional attached only')
                description=asset.get('description');attached=asset.get('attached',{})
            else:raise ValueError(f'assets/{iid}: expected one-sentence string or description/attached dictionary')
            if not isinstance(description,str) or not description.strip():raise ValueError(f'assets/{iid}: description is required')
            index[iid]={'description':description,'parent':parent}
            visit(attached,iid)
    visit(assets)
    return index


def normalize_node_assets(raw):
    """Validate only transport/references; round node layout to three decimals."""
    if set(raw)!={'assets','scene_graph','layout'}:
        raise ValueError('Use exactly three fields: assets, scene_graph, layout; no full analysis report')
    data=copy.deepcopy(raw);asset_index(data['assets']);nodes=set(data['assets'])
    graph=data['scene_graph']
    if not isinstance(graph,list):raise ValueError('scene_graph must be [node_id,relation,node_id] rows')
    for edge in graph:
        if not isinstance(edge,list) or len(edge)!=3 or not all(isinstance(v,str) and v for v in edge):
            raise ValueError('scene_graph row must be [node_id,relation,node_id]')
        if edge[0] not in nodes or edge[2] not in nodes:
            raise ValueError(f'scene_graph may reference top-level node assets only: {edge}')
    if not isinstance(data['layout'],dict):raise ValueError('layout must be keyed by node ID')
    def number(value):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('Layout values must be finite numbers or null')
        rounded=round(value,3)
        return 0.0 if rounded==0 else rounded
    for iid,pose in data['layout'].items():
        if iid not in nodes:raise ValueError(f'layout may reference top-level node assets only: {iid}')
        if pose is None:continue
        if not isinstance(pose,dict) or set(pose)-{'position_xyz','size_wdh','yaw_deg'}:
            raise ValueError(f'layout/{iid}: use position_xyz, size_wdh, yaw_deg only (or null)')
        for field,value in list(pose.items()):
            if value is None:continue
            if field=='yaw_deg':pose[field]=number(value)
            else:
                if not isinstance(value,list) or len(value)!=3:raise ValueError(f'layout/{iid}/{field}: expected three values or null')
                pose[field]=[number(v) for v in value]
    return data
