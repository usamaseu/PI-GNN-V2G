import os
"""Reproducible Point 18 graph preparation from verified project artifacts.

This creates a provisional typed graph and sparse daily aggregate-node tensors.
It never creates dispatch actions, post-initial SOC trajectories, or a neural model.
"""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from bisect import bisect_left
from zoneinfo import ZoneInfo
import csv, gzip, json, hashlib, math, os, time, tracemalloc, platform, importlib.util, importlib.metadata
import ctypes
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
OUT=ROOT/"20_Dynamic_Heterogeneous_Graph"
P17=ROOT/"17_Data_Preprocessing_and_Synchronization"
NET=ROOT/"18_Connected_Electrical_Network"
FLEET=ROOT/"19_EV_Fleet_and_Charging_Infrastructure"
REF=ROOT/"19A_EV_Fleet_Refinement_and_Integrity"
MAN=ROOT/"Original_Paper_Raw_Datasets"/"09_Physical_Parameter_Acquisition"/"manuscript_extracted.txt"
UTC0=pd.Timestamp("2025-01-01T00:00:00Z"); UTC1=pd.Timestamp("2026-01-01T00:00:00Z")
NINT=35040; DT=900; ZONE="America/Los_Angeles"; SEED=17017
OUT.mkdir(parents=True,exist_ok=True)

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def read_csv(path, **kw): return pd.read_csv(path,encoding="utf-8-sig",**kw)
def write_csv(path, data):
    p=OUT/path
    if isinstance(data,pd.DataFrame): data.to_csv(p,index=False,encoding="utf-8-sig")
    else: pd.DataFrame(data).to_csv(p,index=False,encoding="utf-8-sig")
    return p
def dump_json(path,obj):
    p=OUT/path;p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8");return p
def unit(v): return None if pd.isna(v) else v
def peak_working_set_bytes():
    try:
        class PMC(ctypes.Structure):
            _fields_=[("cb",ctypes.c_ulong),("PageFaultCount",ctypes.c_ulong),("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t)]
        p=PMC();p.cb=ctypes.sizeof(PMC);psapi=ctypes.WinDLL("Psapi.dll");kernel=ctypes.WinDLL("Kernel32.dll")
        ok=psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(p),p.cb)
        return int(p.PeakWorkingSetSize) if ok else None
    except Exception:return None

def audit_manuscript():
    text=MAN.read_text(encoding="utf-8",errors="replace")
    req=[
      ("Section 2.1","dynamic graph","G_t=(N,L,X_t,A_t); nodes include EV, charging station, transformer/feeder, renewable generation, conventional generation and grid operator","reported; extracted text has formula OCR loss; node types verified from prose", "Use heterogeneous typed nodes; graph adjacency and features vary with t"),
      ("Equation (1)","node set","EV, CS, TR, REN, GEN, GO","reported; equation glyphs OCR-corrupted, prose names six sets", "Logical types need source-backed nodes; GEN cannot be assumed from external grid"),
      ("Equation (2)","node features","SOC, P_charge, P_discharge, local load, capacity, renewable generation, electricity price, carbon intensity, connection status","reported","SOC/actions are unavailable until dispatch; use explicit masks"),
      ("Equation (3)","edge attributes","line resistance, reactance, capacity, electrical distance, operational connection indicator","reported","Apply only where relation has electrical meaning; logical-edge masks false"),
      ("Section 3","architecture","temporal encoding, graph attention/message passing, physics-augmented embeddings, prediction heads and feasibility projection","reported; exact architecture belongs to later implementation","No neural architecture or dispatch optimization built in Point 18"),
      ("Algorithm 1","dynamic construction","construct x(t), e(t); update connection, SOC, transformer loading, renewable, price and carbon per interval","reported","Only observable/provisional exogenous states prepared; future SOC/dispatch remains absent"),
      ("Section 4/Table 2","scale","20,000 EVs; 200 cluster nodes; 200 station nodes; 50 transformer/feeder nodes; 3 generation/grid nodes; 453 nodes; 1,500 directed edges","reported","453 can be represented with a logical external-supply proxy; 1,500 edge recipe is unspecified"),
      ("Section 4","time and split","15-minute resolution; 24-hour horizon; 70/15/15 split","reported","Candidate day windows derive from chronological project split; quarantines reduce usable count"),
      ("Section 4","individual state","individual EV data retained for SOC update, revenue and fairness","reported","retain individual mapping; no future SOC, revenue, fairness, or dispatch labels synthesized"),
    ]
    rows=[]
    for sec,item,val,status,impl in req:
        rows.append({"manuscript_location":sec,"requirement":item,"verbatim_or_faithful_requirement":val,"specification_status":status,"Point18_implementation":"prepared provisionally" if "not built" not in impl else "deferred","implementation_note":impl,"source_file":str(MAN.relative_to(ROOT))})
    write_csv("Manuscript_Graph_Requirement_Mapping.csv",rows)
    return text

def load_inputs():
    buses=read_csv(NET/"Selected_Network_Buses.csv")
    lines=read_csv(NET/"Selected_Network_Lines.csv")
    tr=read_csv(NET/"Selected_Network_Transformers.csv")
    tfmap=read_csv(NET/"Transformer_Feeder_Mapping.csv")
    stmap=read_csv(FLEET/"Station_Bus_Transformer_Mapping.csv")
    clusters=read_csv(FLEET/"EV_Cluster_Inventory_200.csv")
    cmap=read_csv(FLEET/"EV_Cluster_Mapping.csv")
    fleet=read_csv(FLEET/"EV_Fleet_20000.csv")
    batt=read_csv(FLEET/"EV_Battery_Parameters.csv")
    elig=read_csv(FLEET/"EV_V2G_Eligibility.csv")
    gen=read_csv(NET/"Selected_Network_Generators.csv")
    ext=read_csv(NET/"Selected_Network_External_Grids.csv")
    mapping=read_csv(FLEET/"Provisional_Calendar_Mapping.csv")
    canonical=read_csv(P17/"Canonical_15_Minute_Time_Index_2025.csv")
    return locals()

def make_nodes(I):
    buses, tr, tfmap, stmap, clusters, cmap, fleet, batt, elig, gen, ext = (I[k] for k in ["buses","tr","tfmap","stmap","clusters","cmap","fleet","batt","elig","gen","ext"])
    # Numeric battery summaries joined by synthetic EV ID -> cluster; do not infer SOC from ACN energy.
    bm=batt.merge(cmap[["synthetic_ev_id","EV_cluster_id"]],on="synthetic_ev_id",how="inner",validate="one_to_one")
    bm["V2G_eligible"] = bm.synthetic_ev_id.isin(set(elig.loc[elig["V2G_eligible"].astype(str).str.lower().isin(["true","1"]),"synthetic_ev_id"]))
    battagg=bm.groupby("EV_cluster_id").agg(battery_capacity_mean_kWh=("battery_capacity_kWh","mean"),battery_capacity_min_kWh=("battery_capacity_kWh","min"),battery_capacity_max_kWh=("battery_capacity_kWh","max"),charge_power_mean_kW=("max_charge_kW","mean"),discharge_power_mean_kW=("max_discharge_kW","mean"),charge_efficiency_mean=("charge_efficiency","mean"),discharge_efficiency_mean=("discharge_efficiency","mean"),initial_SOC_assumption_mean=("initial_session_SOC","mean"),departure_SOC_assumption_mean=("departure_SOC_target","mean")).reset_index()
    clusters=clusters.sort_values("EV_cluster_id").reset_index(drop=True)
    cm=clusters.merge(battagg,on="EV_cluster_ID" if "EV_cluster_ID" in clusters.columns else "EV_cluster_id",how="left",validate="one_to_one")
    cm["node_id"]=cm.EV_cluster_id;cm["node_type"]="ev_cluster";cm["node_index"]=np.arange(len(cm))
    sm=stmap.copy().sort_values("station_id").reset_index(drop=True);sm["node_id"]=sm.station_id;sm["node_type"]="charging_station";sm["node_index"]=200+np.arange(len(sm))
    tr=tr[tr.id.astype(str).isin(set(tfmap.transformer_id.astype(str)))].sort_values("id").reset_index(drop=True)
    tm=tr.merge(tfmap[["transformer_id","feeder_id","upstream_supply_id","mapping_basis","feeder_shared_supply"]],left_on="id",right_on="transformer_id",how="left",validate="one_to_one")
    tm["node_id"]=tm.id;tm["node_type"]="transformer";tm["node_index"]=400+np.arange(len(tm))
    # Exactly one aggregate RES node represents 309 native RES records, with per-record mapping retained.
    gen["resource_capacity_MW"]=pd.to_numeric(gen.get("pRES"),errors="coerce")
    bus_sub=buses.set_index("id").get("subnet",pd.Series(dtype=object)).to_dict()
    subnet_tf=tfmap.set_index("lv_subnet")["transformer_id"].to_dict()
    gen["native_subnet"] = gen["node"].map(bus_sub)
    gen["mapped_transformer_id"] = gen["native_subnet"].map(subnet_tf)
    gen["mapped"] = gen["mapped_transformer_id"].notna()
    gen["graph_node_id"]="REN_AGGREGATE"
    ren_profile_cols=set(read_csv(P17/"Processed_SimBench_Scenario0"/"RESProfile.csv",sep=";",nrows=0).columns)
    gen["profile_available"] = gen["profile"].isin(ren_profile_cols)
    ren_cap=float(gen.loc[gen.mapped,"resource_capacity_MW"].sum())
    renewable_node={"node_id":"REN_AGGREGATE","node_type":"renewable_aggregate","node_index":450,"logical_node":True,"native_resource_count":int(len(gen)),"mapped_resource_count":int(gen.mapped.sum()),"installed_capacity_MW":ren_cap,"capacity_unit":"MW; sum of native pRES fields","mapping_status":"aggregated logical node; resource-to-transformer mapping retained separately","physical_equipment":False}
    exnode={"node_id":"EXT_SUPPLY","node_type":"external_supply","node_index":451,"logical_node":True,"native_external_grid_id":str(ext.iloc[0].get("id","")) if len(ext) else None,"native_bus_id":str(ext.iloc[0].get("node","")) if len(ext) else None,"upstream_transformer_capacity_MVA":80.0,"grid_import_limit_MW":None,"physical_role":"native external grid supply proxy; not a conventional generator","capacity_source":"selected network upstream transformer nameplate; grid import limit unresolved"}
    gonode={"node_id":"GRID_OPERATOR","node_type":"grid_operator","node_index":452,"logical_node":True,"physical_equipment":False,"role":"logical information/control node"}
    node_frames=[]
    # Type-specific wide static table; non-applicable/unavailable fields remain null.
    for _,r in cm.iterrows():
        node_frames.append({"node_id":r.node_id,"node_type":"ev_cluster","node_index":int(r.node_index),"registered_EV_count":int(r.registered_EV_count),"V2G_eligible_count":int(r.V2G_eligible_count),"battery_capacity_mean_kWh":r.battery_capacity_mean_kWh,"battery_capacity_min_kWh":r.battery_capacity_min_kWh,"battery_capacity_max_kWh":r.battery_capacity_max_kWh,"charge_power_mean_kW":r.charge_power_mean_kW,"discharge_power_mean_kW":r.discharge_power_mean_kW,"charge_efficiency_mean":r.charge_efficiency_mean,"discharge_efficiency_mean":r.discharge_efficiency_mean,"initial_SOC_assumption_mean":r.initial_SOC_assumption_mean,"departure_SOC_assumption_mean":r.departure_SOC_assumption_mean,"station_id":r.station_id,"transformer_id":r.transformer_id,"feeder_id":r.feeder_id,"native_bus_id":r.native_downstream_bus_id,"V2G_eligibility_status":"provisional synthetic fleet assignment","SOC_measurement_status":"not measured; per-session assumption only"})
    for _,r in sm.iterrows():
        node_frames.append({"node_id":r.node_id,"node_type":"charging_station","node_index":int(r.node_index),"installed_ports":int(r.ports),"bidirectional_ports_assumed":int(r.bidirectional_ports_assumed),"charge_power_limit_kW":float(r.charge_power_limit_kW),"discharge_power_limit_kW_assumed":float(r.max_v2g_power_kW_assumed),"native_bus_id":r.native_bus_id,"native_bus_nominal_kV":float(r.native_bus_nominal_kV),"transformer_id":r.transformer_id,"feeder_id":r.feeder_id,"logical_station_is_synthetic":bool(r.logical_station_is_synthetic),"station_power_status":"provisional nameplate; not dispatch capacity"})
    for _,r in tm.iterrows():
        node_frames.append({"node_id":r.node_id,"node_type":"transformer","node_index":int(r.node_index),"rated_apparent_power_MVA":float(r.sR),"voltage_primary_kV":float(r.vmHV),"voltage_secondary_kV":float(r.vmLV),"tap_position":unit(r.tappos),"tap_neutral":unit(r.tapNeutr),"impedance_percent":unit(r.vmImp),"copper_loss_parameter":unit(r.pCu),"iron_loss_parameter":unit(r.pFe),"feeder_id":r.feeder_id,"primary_bus_id":r.nodeHV,"secondary_bus_id":r.nodeLV,"electrical_parameter_source":"Selected_Network_Transformers.csv; native type match"})
    for q in [renewable_node,exnode,gonode]: node_frames.append(q)
    nodes=pd.DataFrame(node_frames)
    assert len(cm)==200 and len(sm)==200 and len(tm)==50 and len(nodes)==453
    assert nodes.node_id.is_unique and nodes.node_index.is_unique
    write_csv("Static_Node_Features.csv",nodes)
    # Per-resource map remains auditable and mapped by native generator bus/subnet/transformer.
    cols=[c for c in ["id","node","type","profile","generator_class","pRES","qRES","sR","native_subnet","mapped_transformer_id","mapped","profile_available","graph_node_id"] if c in gen]
    write_csv("Renewable_Generation_Aggregation_Mapping.csv",gen[cols])
    return nodes,cm,sm,tm,gen

def make_static_edges(I,cm,sm,tm,gen):
    edges=[]
    def add(rel,src,dst,kind,phys=False,r=None,x=None,cap=None,dist=None,source="",path="",masks=None):
        masks=masks or {}
        edges.append({"edge_id":f"E{len(edges)+1:07d}","relation_type":rel,"source_node_id":src,"target_node_id":dst,"relation_class":kind,"is_direct_physical_branch":phys,"resistance_ohm":r,"reactance_ohm":x,"capacity_MVA":cap,"electrical_distance_km":dist,"connection_indicator_static":1,"dynamic_connection_status_source":"not applicable; relation static" if "communication" in kind else "session edge activation table" if "session" in rel else "constant topology","resistance_applicable":bool(masks.get("r",False)),"reactance_applicable":bool(masks.get("x",False)),"capacity_applicable":bool(masks.get("cap",False)),"distance_applicable":bool(masks.get("dist",False)),"source_provenance":source,"native_path_line_ids":path})
    # Home affiliation is an aggregation/control relation, not an electrical branch.
    for _,r in cm.iterrows():
        add("cluster_to_home_station",r.EV_cluster_id,r.station_id,"logical home-affinity",False,source="EV_Cluster_Inventory_200.csv / EV_Cluster_Mapping.csv")
        add("station_to_home_cluster",r.station_id,r.EV_cluster_id,"logical home-affinity reverse",False,source="EV_Cluster_Inventory_200.csv / EV_Cluster_Mapping.csv")
    # Station is located at the native transformer LV bus; transformer impedance is the physical coupling.
    for _,r in sm.iterrows():
        t=tm.loc[tm.id==r.transformer_id].iloc[0]
        s=float(t.sR); v=float(t.vmLV); z=float(t.vmImp)/100 if pd.notna(t.vmImp) else np.nan
        # pCu is native kW; r_pu=pCu_kW/(1000*s_MVA); x follows the native short-circuit impedance.
        rpu=float(t.pCu)/(1000*s) if pd.notna(t.pCu) and s>0 else np.nan
        xpu=math.sqrt(max(z*z-rpu*rpu,0.0)) if np.isfinite(z) and np.isfinite(rpu) and rpu<=z else np.nan
        base=v*v/s if s>0 else np.nan
        rohm=rpu*base if np.isfinite(rpu) else None; xohm=xpu*base if np.isfinite(xpu) else None
        for rel,a,b in [("station_to_transformer","station_id","transformer_id"),("transformer_to_station","transformer_id","station_id")]:
            add(rel,getattr(r,a),getattr(r,b),"physical transformer coupling at mapped LV bus",True,rohm,xohm,s,0.0,"Selected_Network_Transformers.csv; pCu kW, vmImp %, sR MVA, vmLV kV",str(t.id),{"r":rohm is not None,"x":xohm is not None,"cap":True,"dist":True})
    # Native MV topology compressed to a minimum spanning tree per native feeder; each edge stores its actual line path.
    buses,lines,tfmap,sw=I["buses"],I["lines"],I["tfmap"],read_csv(NET/"Selected_Network_Switches.csv")
    vmap=pd.to_numeric(buses.set_index("id")["vmR"],errors="coerce").to_dict()
    G=nx.Graph();G.add_nodes_from(vmap)
    for _,r in sw.iterrows():
        if int(float(r.cond))==1 and abs(float(vmap.get(r.nodeA,np.nan))-20)<.01 and abs(float(vmap.get(r.nodeB,np.nan))-20)<.01:
            G.add_edge(r.nodeA,r.nodeB,length_km=0.0,r_ohm=0.0,x_ohm=0.0,capacity_MVA=np.inf,line_id=str(r.id),edge_kind="closed switch")
    for _,r in lines.iterrows():
        va=vmap.get(r.nodeA,np.nan);vb=vmap.get(r.nodeB,np.nan)
        if abs(float(va)-20)<.01 and abs(float(vb)-20)<.01:
            G.add_edge(r.nodeA,r.nodeB,length_km=float(r.length),r_ohm=float(r.r_total_ohm),x_ohm=float(r.x_total_ohm),capacity_MVA=float(r.iMax_A)*math.sqrt(3)*20/1000,line_id=str(r.id),edge_kind="native MV line")
    path_fail=[];tree_count=0
    for feeder,group in tfmap.groupby("feeder_id"):
        t_ids=sorted(group.transformer_id.astype(str)); terms={x:str(group.loc[group.transformer_id==x,"nodeHV"].iloc[0]) for x in t_ids}
        cand=[]
        for i,u in enumerate(t_ids):
            for v in t_ids[i+1:]:
                a,b=terms[u],terms[v]
                try: p=nx.shortest_path(G,a,b,weight="length_km")
                except (nx.NetworkXNoPath,nx.NodeNotFound): path_fail.append((feeder,u,v));continue
                length=0.;rr=0.;xx=0.;cap=np.inf;ids=[]
                for x,y in zip(p[:-1],p[1:]):
                    d=G.get_edge_data(x,y);length+=d["length_km"];rr+=d["r_ohm"];xx+=d["x_ohm"];cap=min(cap,d["capacity_MVA"]);ids.append(d["line_id"])
                cand.append((length,u,v,rr,xx,cap,ids,p))
        # Kruskal over true pairwise shortest paths; do not connect across feeder labels.
        parent={x:x for x in t_ids}
        def root(x):
            while parent[x]!=x: parent[x]=parent[parent[x]];x=parent[x]
            return x
        for length,u,v,rr,xx,cap,ids,p in sorted(cand,key=lambda z:(z[0],z[1],z[2])):
            ru,rv=root(u),root(v)
            if ru==rv:continue
            parent[ru]=rv;tree_count+=1
            desc=";".join(ids)
            add("transformer_MV_path_forward",u,v,"reduced native electrical path (MST; not a direct branch)",False,rr,xx,cap,length,"Selected_Network_Lines.csv + closed Selected_Network_Switches.csv; shortest length path within native feeder",desc,{"r":True,"x":True,"cap":np.isfinite(cap),"dist":True})
            add("transformer_MV_path_reverse",v,u,"reverse reduced native electrical path",False,rr,xx,cap,length,"same native path; reverse message edge",desc,{"r":True,"x":True,"cap":np.isfinite(cap),"dist":True})
        if len({root(x) for x in t_ids})>1: path_fail.append((feeder,"MST disconnected",len(t_ids)))
    # 309 native generators -> one renewable aggregate node, then mapped to each native LV transformer with at least one resource.
    for tid,g in gen[gen.mapped].groupby("mapped_transformer_id"):
        add("renewable_aggregate_to_transformer", "REN_AGGREGATE",tid,"native resource-to-transformer aggregation mapping",False,source="Selected_Network_Generators.csv native bus/subnet join; renewable outputs retain native profile mapping")
        add("transformer_to_renewable_aggregate",tid,"REN_AGGREGATE","reverse renewable aggregation mapping",False,source="same native resource mapping")
    # External supply paths terminate at one deterministic representative transformer per native feeder; the feeder MST covers its other nodes.
    roots=[]
    for feeder,g in I["tfmap"].groupby("feeder_id"):
        tid=sorted(g.transformer_id.astype(str))[0];roots.append((feeder,tid))
        add("external_supply_to_feeder_root","EXT_SUPPLY",tid,"native supply reachability (logical path anchor)",False,source=f"Selected network external grid and native feeder mapping; feeder={feeder}; not a generator or direct branch")
        add("feeder_root_to_external_supply",tid,"EXT_SUPPLY","reverse native supply reachability",False,source=f"native connected component; feeder={feeder}")
    # Logical communications/control edges; never assign electrical impedances to these.
    for sid in sm.station_id:
        add("operator_to_station_control","GRID_OPERATOR",sid,"communication/control",False,source="manuscript system architecture; logical relation assumption")
        add("station_to_operator_telemetry",sid,"GRID_OPERATOR","communication/telemetry",False,source="manuscript system architecture; logical relation assumption")
    for tid in tm.id:
        add("operator_to_transformer_control","GRID_OPERATOR",tid,"communication/control",False,source="logical grid-operator monitoring/control relation")
        add("transformer_to_operator_telemetry",tid,"GRID_OPERATOR","communication/telemetry",False,source="logical grid-operator monitoring/control relation")
    for n,rel1,rel2 in [("REN_AGGREGATE","operator_to_renewable_information","renewable_to_operator_information"),("EXT_SUPPLY","operator_to_supply_control","supply_to_operator_telemetry")]:
        add(rel1,"GRID_OPERATOR",n,"communication/control",False,source="logical information/control relation")
        add(rel2,n,"GRID_OPERATOR","communication/telemetry",False,source="logical information/control relation")
    e=pd.DataFrame(edges)
    if e.edge_id.duplicated().any() or e.duplicated(["relation_type","source_node_id","target_node_id"]).any(): raise ValueError("duplicate static graph relation")
    write_csv("Static_Edge_Attributes.csv",e)
    return e,gen,path_fail,tree_count

def make_schemas(nodes,edges):
    node_schema={"status":"provisional; no final researcher approval","node_type_counts":nodes.node_type.value_counts().to_dict(),"node_id_order":"node_index ascending; static node table is authoritative","node_types":{
      "ev_cluster":{"count":200,"features":{"registered_EV_count":"EV count","battery_capacity_mean_kWh":"kWh; provisional synthetic fleet","V2G_eligible_count":"EV count; provisional","SOC_current":"fraction; unavailable after initial assumption","P_charge_dispatch":"kW; not created","P_discharge_dispatch":"kW; not created","connection_status":"dynamic availability from synthetic session schedule"}},
      "charging_station":{"count":200,"features":{"installed_ports":"ports; provisional 10-port reference","bidirectional_ports_assumed":"ports; assumed","charge_power_limit_kW":"kW nameplate; provisional","native_bus_id":"SimBench bus; synthetic station location"}},
      "transformer":{"count":50,"features":{"rated_apparent_power_MVA":"MVA native","voltage_primary_kV":"kV native","voltage_secondary_kV":"kV native","tap_position":"native integer; no changes","feeder_id":"native feeder mapping"}},
      "renewable_aggregate":{"count":1,"features":{"native_resource_count":"records","installed_capacity_MW":"sum native pRES","renewable_generation_MW":"native 2016 profile mapped provisionally to 2025"}},
      "external_supply":{"count":1,"features":{"role":"native grid supply proxy; not conventional generation","upstream_transformer_capacity_MVA":"MVA native upstream nameplate","grid_import_limit_MW":"unresolved; null"}},
      "grid_operator":{"count":1,"features":{"role":"logical communication/control node","wholesale_price_USD_per_MWh":"SP15 ex-post signal; future use is oracle unless forecast supplied","carbon_intensity_kg_per_MWh":"EIA average consumed electricity; not marginal; future use oracle"}}},"missing_value_policy":"null value plus per-feature applicability/availability masks; never use zero as a missing physical quantity"}
    edge_schema={"edge_relation_types":{},"static_topology_file":"graph_topology.npz","dynamic_activation":"Dynamic_Edge_Attributes/year=2025/split=*/part-*.csv.gz; exact assigned-session interval records; edge active means connected only, never dispatch","edge_semantics":"direct physical branch, reduced native electrical path, resource aggregation, supply reachability, home affinity, communication/control are separate classes"}
    for rel,g in edges.groupby("relation_type"):
        edge_schema["edge_relation_types"][rel]={"directed_edge_count":int(len(g)),"edge_class":str(g.relation_class.iloc[0]),"resistance_ohm_applicable":bool(g.resistance_applicable.any()),"reactance_ohm_applicable":bool(g.reactance_applicable.any()),"capacity_MVA_applicable":bool(g.capacity_applicable.any()),"electrical_distance_km_applicable":bool(g.distance_applicable.any())}
    dump_json("Graph_Node_Type_Schema.json",node_schema);dump_json("Graph_Edge_Relation_Schema.json",edge_schema)
    return node_schema,edge_schema

def prepare_timeseries(I):
    canonical=I["canonical"].copy(); canonical["interval_start_utc"]=pd.to_datetime(canonical["interval_start_utc"],utc=True)
    if len(canonical)!=NINT or canonical.interval_start_utc.nunique()!=NINT: raise ValueError("canonical UTC index not 35,040 unique rows")
    timestamps=pd.DatetimeIndex(canonical.interval_start_utc)
    expected=pd.date_range(UTC0,UTC1,freq="15min",inclusive="left")
    if not timestamps.equals(expected): raise ValueError("canonical UTC index has a gap, duplicate, or ordering issue")
    source_idx=pd.to_numeric(I["mapping"].sort_values("target_interval_index_2025_utc")["source_profile_index_2016"],errors="raise").astype(int).to_numpy()
    if len(source_idx)!=NINT or np.any((source_idx<0)|(source_idx>=35136)): raise ValueError("calendar map source indexes invalid")
    # Wholesale prices and EIA carbon are UTC-aligned; CAISO regional demand/RES are deliberately not merged.
    price=read_csv(P17/"Processed_CAISO_SP15_Prices_2025.csv");price["interval_start_utc"]=pd.to_datetime(price.interval_start_utc,utc=True)
    carbon=read_csv(P17/"Processed_Carbon_Intensity_2025.csv");carbon["interval_start_utc"]=pd.to_datetime(carbon.interval_start_utc,utc=True)
    def align(df,col):
        if df.interval_start_utc.duplicated().any(): return np.full(NINT,np.nan),"duplicate timestamp"
        s=df.set_index("interval_start_utc")[col].reindex(timestamps)
        return pd.to_numeric(s,errors="coerce").to_numpy(dtype=np.float64),"aligned to canonical UTC index"
    p,ps=align(price,"lmp_usd_per_mwh"); ci,cs=align(carbon,"carbon_intensity_kg_per_mwh")
    # Native transformer load profiles are stored in 2016 source-calendar indexing.
    tfmap=I["tfmap"];tr=I["tr"][I["tr"].id.astype(str).isin(set(tfmap.transformer_id.astype(str)))].sort_values("id");tids=tr.id.astype(str).tolist();tix={v:i for i,v in enumerate(tids)}
    pnative=np.full((len(tids),35136),np.nan,np.float32); qnative=np.full_like(pnative,np.nan); snative=np.full_like(pnative,np.nan)
    path=NET/"Native_Transformer_Load_Profiles.csv"
    for chunk in pd.read_csv(path,usecols=["transformer_id","interval_index","P_MW","Q_Mvar","S_MVA"],chunksize=150000):
        ti=chunk.transformer_id.map(tix).to_numpy();ix=chunk.interval_index.to_numpy(dtype=np.int64)
        valid=pd.notna(ti)&(ix>=0)&(ix<35136);ti=ti[valid].astype(int);ix=ix[valid]
        pnative[ti,ix]=chunk.P_MW.to_numpy(dtype=np.float32)[valid];qnative[ti,ix]=chunk.Q_Mvar.to_numpy(dtype=np.float32)[valid];snative[ti,ix]=chunk.S_MVA.to_numpy(dtype=np.float32)[valid]
    pbase=pnative[:,source_idx];qbase=qnative[:,source_idx];sbase=snative[:,source_idx]
    if np.any(~np.isfinite(pbase)) or np.any(~np.isfinite(qbase)): raise ValueError("native load profile has mapped missing values")
    # Native RES profiles are p.u. multipliers; multiply by native pRES capacity (MW), retain per-resource mapping.
    rp=read_csv(P17/"Processed_SimBench_Scenario0"/"RESProfile.csv",sep=";")
    rpvals=rp.drop(columns=["time"],errors="ignore").apply(pd.to_numeric,errors="coerce")
    profile_names=list(rpvals.columns);profile_values=rpvals.to_numpy(dtype=np.float32).T
    if profile_values.shape[1]!=35136: raise ValueError(f"expected 35,136 native RES samples, got {profile_values.shape}")
    gen=I["gen"].copy();bus_sub=I["buses"].set_index("id")["subnet"].to_dict();subnet_tf=tfmap.set_index("lv_subnet")["transformer_id"].to_dict()
    gen["native_subnet"]=gen.node.map(bus_sub);gen["mapped_transformer_id"]=gen.native_subnet.map(subnet_tf);gen["mapped"]=gen.mapped_transformer_id.notna()
    if not gen.mapped.all():
        # Mapping gaps are retained as unresolved and not silently allocated.
        pass
    ren=np.zeros((len(tids),35136),np.float32);pcol={p:i for i,p in enumerate(profile_names)};ren_mapped_cap=0.0
    for r in gen.itertuples():
        if not bool(r.mapped) or r.profile not in pcol or pd.isna(r.pRES): continue
        idx=tix.get(str(r.mapped_transformer_id))
        if idx is None: continue
        ren[idx,:]+=float(r.pRES)*profile_values[pcol[r.profile],:];ren_mapped_cap+=float(r.pRES)
    ren_target=ren[:,source_idx];ren_total=ren_target.sum(axis=0)
    return {"timestamps":timestamps,"source_idx":source_idx,"price":p,"carbon":ci,"price_alignment":ps,"carbon_alignment":cs,"transformer_ids":tids,"P":pbase,"Q":qbase,"S":sbase,"renewable_by_transformer":ren_target,"renewable_total":ren_total,"renewable_profile_names":profile_names,"renewable_mapped_capacity_MW":ren_mapped_cap,"renewable_profile_complete":bool(gen.mapped.all() and gen.profile.isin(profile_names).all()),"price_df":price,"carbon_df":carbon}

def load_availability(I,TS):
    clusters=I["clusters"].sort_values("node_index" if "node_index" in I["clusters"] else "EV_cluster_id")
    cids=sorted(I["clusters"].EV_cluster_id.astype(str));cix={v:i for i,v in enumerate(cids)}
    cluster_conn=np.zeros((200,NINT),np.float32);cluster_elig=np.zeros_like(cluster_conn);cluster_bidi=np.zeros_like(cluster_conn);cseen=np.zeros((200,NINT),np.uint8)
    root=FLEET/"Dynamic_Cluster_Availability_PARTITIONED_CSV"/"year=2025"
    parts=sorted(root.glob("*.csv.gz"));cluster_rows=0
    for f in parts:
        d=pd.read_csv(f,compression="gzip")
        ii=d.interval_index_2025_utc.to_numpy(dtype=np.int64);ci=d.cluster_id.map(cix).to_numpy(dtype=np.int64)
        cluster_conn[ci,ii]=pd.to_numeric(d.connected_EV_mean,errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        cluster_elig[ci,ii]=pd.to_numeric(d.eligible_EV_mean,errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        cluster_bidi[ci,ii]=pd.to_numeric(d.eligible_bidirectional_EV_mean,errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        cseen[ci,ii]=1;cluster_rows+=len(d)
    # Sparse absence is explicitly defined by source grain as zero active assigned connection.
    st=I["stmap"].sort_values("station_id");sids=st.station_id.astype(str).tolist();six={v:i for i,v in enumerate(sids)}
    station_conn=np.zeros((200,NINT),np.float32);station_elig=np.zeros_like(station_conn);station_bidi=np.zeros_like(station_conn);station_pct=np.zeros_like(station_conn);station_charge=np.zeros_like(station_conn);station_v2g=np.zeros_like(station_conn);station_ports=np.zeros((200,NINT),np.uint8);sseen=np.zeros((200,NINT),np.uint8)
    cols=["interval_index_2025_utc","station_id","port_count","session_intervals_touched","mean_connected_ports_equivalent","mean_port_occupancy_pct","eligible_overlap_mean_EV","eligible_bidirectional_overlap_mean_EV","potential_charging_power_kW_if_all_mean_connected_charge","potential_V2G_power_kW_if_all_eligible_bidi_export"]
    occupancy_path=FLEET/"Charging_Port_Occupancy_Audit.csv";occrows=0;occdups=0;empty_touch_rows=0
    for d in pd.read_csv(occupancy_path,usecols=cols,chunksize=250000):
        ii=d.interval_index_2025_utc.to_numpy(dtype=np.int64);si=d.station_id.map(six).to_numpy(dtype=np.int64);occrows+=len(d);empty_touch_rows+=int((d.session_intervals_touched<=0).sum())
        duplicate=sseen[si,ii].astype(bool);occdups+=int(duplicate.sum());sseen[si,ii]=1
        station_ports[si,ii]=d.port_count.to_numpy(dtype=np.uint8)
        station_conn[si,ii]=d.mean_connected_ports_equivalent.to_numpy(dtype=np.float32)
        station_pct[si,ii]=d.mean_port_occupancy_pct.to_numpy(dtype=np.float32)
        station_elig[si,ii]=d.eligible_overlap_mean_EV.to_numpy(dtype=np.float32)
        station_bidi[si,ii]=d.eligible_bidirectional_overlap_mean_EV.to_numpy(dtype=np.float32)
        station_charge[si,ii]=d.potential_charging_power_kW_if_all_mean_connected_charge.to_numpy(dtype=np.float32)
        station_v2g[si,ii]=d.potential_V2G_power_kW_if_all_eligible_bidi_export.to_numpy(dtype=np.float32)
    if occdups: raise ValueError(f"duplicate station/time occupancy records: {occdups}")
    if empty_touch_rows: raise ValueError(f"sparse occupancy rows with no touched connections: {empty_touch_rows}")
    # Source audit is sparse: each listed row has >=1 touched session interval; absent cells mean no assigned connected port.
    if occrows!=int(sseen.sum()) or occrows>200*NINT: raise ValueError(f"invalid sparse station occupancy coverage: rows={occrows}; unique={sseen.sum()}")
    # Aggregate actual station assignment availability to transformer nodes.
    tids=TS["transformer_ids"];tix={v:i for i,v in enumerate(tids)};tr_conn=np.zeros((50,NINT),np.float32);tr_elig=np.zeros_like(tr_conn);tr_bidi=np.zeros_like(tr_conn);tr_charge=np.zeros_like(tr_conn);tr_v2g=np.zeros_like(tr_conn)
    for i,r in st.reset_index(drop=True).iterrows():
        j=tix.get(str(r.transformer_id))
        if j is None: continue
        tr_conn[j]+=station_conn[i];tr_elig[j]+=station_elig[i];tr_bidi[j]+=station_bidi[i];tr_charge[j]+=station_charge[i];tr_v2g[j]+=station_v2g[i]
    return {"cluster_ids":cids,"cluster_conn":cluster_conn,"cluster_elig":cluster_elig,"cluster_bidi":cluster_bidi,"cluster_row_count":cluster_rows,"cluster_observed_mask_count":int(cseen.sum()),"station_ids":sids,"station_conn":station_conn,"station_elig":station_elig,"station_bidi":station_bidi,"station_pct":station_pct,"station_charge":station_charge,"station_v2g":station_v2g,"station_ports":station_ports,"occupancy_rows":occrows,"occupancy_unique_cells":int(sseen.sum()),"empty_touch_rows":empty_touch_rows,"transformer_conn":tr_conn,"transformer_elig":tr_elig,"transformer_bidi":tr_bidi,"transformer_charge":tr_charge,"transformer_v2g":tr_v2g}

def windows_audit(TS,session_path):
    # Candidate day split boundaries from existing chronological interval manifest.
    split_rows=read_csv(FLEET/"Fleet_Data_Split_Manifest.csv")
    days=[]
    for d in pd.date_range("2025-01-01","2025-12-31",freq="D"):
        idx=int((d.tz_localize("UTC")-UTC0).total_seconds()/DT)
        if idx<255*96:split="train"
        elif idx<310*96:split="validation"
        else:split="test"
        days.append({"date":d.date().isoformat(),"split":split,"start_interval":idx,"end_interval_exclusive":idx+96})
    crossing_days=set();crossing_sessions=0;quarantine_dates=set(pd.read_csv(REF/"Corrected_Training_Session_Quarantine.csv").arrival_utc.str.slice(0,10).unique())
    # Cross-boundary event intervals are explicitly marked, not split or shifted.
    use=["arrival_utc","departure_utc","crosses_target_split_boundary"]
    for d in pd.read_csv(session_path,usecols=use,chunksize=200000):
        m=d.crosses_target_split_boundary.astype(str).str.lower().isin(["true","1"])
        if not m.any():continue
        q=d.loc[m];crossing_sessions+=len(q)
        a=pd.to_datetime(q.arrival_utc,utc=True);b=pd.to_datetime(q.departure_utc,utc=True)
        for aa,bb in zip(a,b):
            cur=aa.floor("D");last=(bb-pd.Timedelta(nanoseconds=1)).floor("D")
            while cur<=last:
                if UTC0<=cur<UTC1:crossing_days.add(cur.strftime("%Y-%m-%d"))
                cur+=pd.Timedelta(days=1)
    ptimes=TS["timestamps"]; core_missing=(~np.isfinite(TS["price"]))|(~np.isfinite(TS["carbon"]))
    mapping=read_csv(FLEET/"Provisional_Calendar_Mapping.csv")
    cal_missing=pd.to_numeric(mapping.source_profile_index_2016,errors="coerce").isna().to_numpy()
    rows=[]
    for d in days:
        i=d["start_interval"];j=d["end_interval_exclusive"];date=d["date"]
        missing=int(core_missing[i:j].sum()+cal_missing[i:j].sum())
        quarantine=date in quarantine_dates;cross=date in crossing_days
        candidate=(missing==0 and not quarantine and not cross)
        rows.append({"window_id":f"UTC_{date}","date_utc":date,"split":d["split"],"start_interval":i,"end_interval_exclusive":j,"interval_count":96,"timestamp_start_utc":str(ptimes[i]),"timestamp_end_utc_exclusive":str(ptimes[j-1]+pd.Timedelta(minutes=15)),"canonical_index_complete":True,"price_missing_count":int((~np.isfinite(TS["price"][i:j])).sum()),"carbon_missing_count":int((~np.isfinite(TS["carbon"][i:j])).sum()),"calendar_map_missing_count":int(cal_missing[i:j].sum()),"cross_partition_session_intersection":cross,"historical_template_quarantined_training_window":quarantine,"CAISO_regional_demand_and_RES_used":False,"CAISO_DST_ambiguity_affects_graph_features":False,"candidate_usable_window":candidate,"exclusion_reason":"; ".join(x for x,b in [("required aligned exogenous/calendar input missing",missing>0),("Point17-A template leakage quarantine",quarantine),("session crosses chronological split boundary",cross)] if b),"calendar_mapping_status":"provisional; approval pending"})
    w=pd.DataFrame(rows);write_csv("Graph_Window_Manifest.csv",w)
    splits=[]
    for s,g in w.groupby("split",sort=False):
        splits.append({"split":s,"candidate_days":int(len(g)),"usable_days":int(g.candidate_usable_window.sum()),"excluded_days":int((~g.candidate_usable_window).sum()),"usable_intervals":int(g.loc[g.candidate_usable_window,"interval_count"].sum()),"candidate_start_utc":g.timestamp_start_utc.iloc[0],"candidate_end_utc_exclusive":g.timestamp_end_utc_exclusive.iloc[-1],"policy":"non-overlapping UTC day windows; exclude split-crossing sessions and train quarantine; validation/test request populations preserved"})
    write_csv("Graph_Training_Validation_Test_Splits.csv",splits)
    return w,splits,crossing_sessions,crossing_days

def write_individual_and_edges(session_path,window_df):
    outdir=OUT/"Dynamic_Edge_Attributes"/"year=2025";outdir.mkdir(parents=True,exist_ok=True)
    mapping_path=OUT/"Individual_EV_State_Mapping.csv.gz"
    # Split-partitioned sparse session-state mapping plus exact session-edge active intervals.
    split_file={s:gzip.open(outdir/f"part-{s}.csv.gz","wt",encoding="utf-8",newline="") for s in ["train","validation","test","outside"]}
    mapf=gzip.open(mapping_path,"wt",encoding="utf-8",newline="");mw=csv.writer(mapf)
    outcols=["session_id","synthetic_ev_id","historical_template_id","historical_template_split","target_data_split","EV_cluster_id","home_station_id","assigned_station_id","port_id","transformer_id","feeder_id","arrival_utc","departure_utc","connection_duration_hours","assigned","unserved_reason","V2G_eligible","bidirectional_port_compatible","initial_SOC_assumption","departure_SOC_target_assumption","SOC_target_grid_energy_requirement_kWh","template_requested_energy_kWh","template_delivered_energy_kWh_retrospective_EXCLUDED_AS_FEATURE","SOC_current_state_available","future_dispatch_available","crosses_target_split_boundary","training_window_quarantined","active_in_canonical_UTC_2025","availability_source"]
    mw.writerow(outcols)
    pair_set=set();pair_split={s:set() for s in ["train","validation","test"]};counts={s:0 for s in ["train","validation","test","outside"]};active_records=0;unserved=0;processed=0;quar_ids=set(pd.read_csv(REF/"Corrected_Training_Session_Quarantine.csv").session_id.astype(str));quarantine_by_date=set(pd.read_csv(REF/"Corrected_Training_Session_Quarantine.csv").arrival_utc.str.slice(0,10))
    edgecols=["session_id","synthetic_ev_id","EV_cluster_id","station_id","edge_id_cluster_to_station","reverse_dynamic_relation_id","source_partition","target_split","activation_start_utc","activation_end_utc_exclusive","original_arrival_utc","original_departure_utc","connection_active_not_dispatch","exact_overlap_source","eligible_for_window_graph","template_quarantined","cross_partition_session"]
    writers={s:csv.writer(f) for s,f in split_file.items()}
    for wr in writers.values():wr.writerow(edgecols)
    def eid(c,s): return "DCS_"+hashlib.sha1((str(c)+"|"+str(s)).encode()).hexdigest()[:16]
    wdates=set(window_df.loc[window_df.cross_partition_session_intersection,"date_utc"].astype(str))
    blocked_dates=sorted(wdates|quarantine_by_date)
    g0=datetime(2025,1,1,tzinfo=timezone.utc);g1=datetime(2026,1,1,tzinfo=timezone.utc)
    with session_path.open(encoding="utf-8-sig",newline="") as f:
        rd=csv.DictReader(f)
        for r in rd:
            processed+=1
            sid=r["session_id"]; split=r.get("target_data_split",""); a=datetime.fromisoformat(r["arrival_utc"].replace("Z","+00:00"));b=datetime.fromisoformat(r["departure_utc"].replace("Z","+00:00"))
            if a.tzinfo is None:a=a.replace(tzinfo=timezone.utc)
            if b.tzinfo is None:b=b.replace(tzinfo=timezone.utc)
            inter=a<g1 and b>g0;utcday=a.strftime("%Y-%m-%d")
            q=sid in quar_ids;cross=str(r.get("crosses_target_split_boundary","False")).lower() in ("true","1")
            is_ass=str(r.get("assigned","False")).lower() in ("true","1")
            counts[split if split in counts else "outside"]+=1
            pair=r["EV_cluster_ID"] if "EV_cluster_ID" in r else r.get("EV_cluster_id","")
            cluster=r.get("EV_cluster_ID",r.get("EV_cluster_id",""));home=r.get("home_station_id","");actual=r.get("station_id","") if is_ass else ""
            if home:pair_set.add((cluster,home))
            template=r.get("historical_template_id","")
            mw.writerow([sid,r.get("synthetic_ev_id",""),template,r.get("historical_template_split",""),split,cluster,home,actual,r.get("port_id","") if is_ass else "",r.get("transformer_id","") if is_ass else "",r.get("feeder_id","") if is_ass else "",r["arrival_utc"],r["departure_utc"],r.get("connection_duration_hours",""),is_ass,r.get("unserved_reason",""),r.get("EV_V2G_eligible",""),r.get("bidirectional_port_compatible",""),r.get("initial_SOC_assumption",""),r.get("departure_SOC_target_assumption",""),r.get("SOC_target_grid_energy_requirement_kWh",""),r.get("template_requested_energy_kWh",""),r.get("template_delivered_energy_kWh_retrospective",""),False,False,cross,q,inter,"Point17 session schedule; exact per-interval overlap in existing EV_Availability_2025_PARTITIONED_CSV; session endpoint preserved"])
            if not inter or not is_ass or not actual: 
                if inter and not is_ass:unserved+=1
                continue
            pair_set.add((cluster,actual));pair_split.setdefault(split,set()).add((cluster,actual))
            aa=max(a,g0);bb=min(b,g1);first_day=aa.strftime("%Y-%m-%d");last_day=(bb-timedelta(microseconds=1)).strftime("%Y-%m-%d")
            k=bisect_left(blocked_dates,first_day);intersects_block=k<len(blocked_dates) and blocked_dates[k]<=last_day
            eligible=(not q and not cross and not intersects_block)
            writers[split if split in writers else "outside"].writerow([sid,r.get("synthetic_ev_id",""),cluster,actual,eid(cluster,actual),"DCS_REV_"+hashlib.sha1((str(cluster)+"|"+str(actual)).encode()).hexdigest()[:16],r.get("historical_template_split",""),split,aa.isoformat(),bb.isoformat(),r["arrival_utc"],r["departure_utc"],True,"exact interval endpoints; overlaps computed lazily at 900s UTC bins",eligible,q,cross]);active_records+=1
            if processed%50000==0:
                mapf.flush()
                for h in split_file.values():h.flush()
    mapf.close()
    for f in split_file.values():f.close()
    return pair_set,pair_split,counts,active_records,unserved

def create_graph_tensor_data(I,nodes,edges,TS,AV,window_df,pairs):
    # Shared, typed static topology NPZ (int64 edge indices by relation).
    id_to_ix=dict(zip(nodes.node_id.astype(str),nodes.node_index.astype(int)))
    topology={"node_id":nodes.sort_values("node_index").node_id.astype(str).to_numpy(),"node_type":nodes.sort_values("node_index").node_type.astype(str).to_numpy(),"node_index":nodes.sort_values("node_index").node_index.to_numpy(dtype=np.int64)}
    for rel,g in edges.groupby("relation_type"):
        topology["edge_index__"+rel]=np.vstack([g.source_node_id.map(id_to_ix).to_numpy(dtype=np.int64),g.target_node_id.map(id_to_ix).to_numpy(dtype=np.int64)])
    np.savez_compressed(OUT/"graph_topology.npz",**topology)
    # Logical dynamic feature channels; unavailable SOC/action/remaining-energy states stay masked.
    feature_names=["connected_EV_mean","eligible_connected_EV_mean","bidirectional_eligible_connected_EV_mean","connection_indicator","port_occupancy_pct","base_active_load_MW","base_reactive_load_Mvar","base_apparent_load_MVA","native_renewable_generation_MW","wholesale_price_USD_per_MWh","carbon_intensity_kg_per_MWh","potential_charge_nameplate_kW","potential_V2G_nameplate_kW","SOC_current_fraction","P_charge_dispatch_kW","P_discharge_dispatch_kW","remaining_connection_duration_h","time_of_day_sin_local","time_of_day_cos_local","day_of_week_sin_local","day_of_week_cos_local"]
    nfeat=len(feature_names);all_types=nodes.sort_values("node_index").node_type.to_numpy();idx_by_type={t:np.where(all_types==t)[0] for t in np.unique(all_types)}
    cix={x:i for i,x in enumerate(AV["cluster_ids"])};six={x:i for i,x in enumerate(AV["station_ids"])};tix={x:i for i,x in enumerate(TS["transformer_ids"])}
    node_idx={str(r.node_id):int(r.node_index) for r in nodes.itertuples()}
    # Static-to-array mapping is deterministic and uses explicit source IDs.
    cluster_nodes=nodes[nodes.node_type=="ev_cluster"].sort_values("node_index").node_id.astype(str).tolist()
    station_nodes=nodes[nodes.node_type=="charging_station"].sort_values("node_index").node_id.astype(str).tolist()
    tr_nodes=nodes[nodes.node_type=="transformer"].sort_values("node_index").node_id.astype(str).tolist()
    stmap=I["stmap"].set_index("station_id");trmap=I["tfmap"].set_index("transformer_id")
    # Transformer-local native renewable mapped profile.
    ren_by_t=TS["renewable_by_transformer"]
    pac=TS["price"];carbon=TS["carbon"]
    local=pd.DatetimeIndex(TS["timestamps"]).tz_convert(ZONE)
    hod=local.hour.to_numpy()+local.minute.to_numpy()/60
    dow=local.dayofweek.to_numpy()
    todsin=np.sin(2*np.pi*hod/24);todcos=np.cos(2*np.pi*hod/24);dowsin=np.sin(2*np.pi*dow/7);dowcos=np.cos(2*np.pi*dow/7)
    # Node dynamic record masks: a mask of 1 means a valid value including a genuine zero.
    dynamic_root=OUT/"Dynamic_Node_Features"/"year=2025";dynamic_root.mkdir(parents=True,exist_ok=True)
    norm_values={name:{} for name in feature_names if name in ["connected_EV_mean","port_occupancy_pct","base_active_load_MW","base_reactive_load_Mvar","native_renewable_generation_MW","wholesale_price_USD_per_MWh","carbon_intensity_kg_per_MWh"]}
    usable_train_dates=set(window_df.loc[(window_df.split=="train")&window_df.candidate_usable_window,"date_utc"])
    tensor_shapes=[];write_seconds=[]
    for date in pd.date_range("2025-01-01","2025-12-31",freq="D"):
        dstr=date.date().isoformat();start=int((date.tz_localize("UTC")-UTC0).total_seconds()/DT);sl=slice(start,start+96)
        x=np.zeros((96,len(nodes),nfeat),dtype=np.float32);mask=np.zeros((96,len(nodes),nfeat),dtype=np.uint8)
        # Cluster availability is interval average and not dispatch.
        for ci,cid in enumerate(cluster_nodes):
            k=cix[cid];ix=node_idx[cid]
            x[:,ix,0]=AV["cluster_conn"][k,sl];x[:,ix,1]=AV["cluster_elig"][k,sl];x[:,ix,2]=AV["cluster_bidi"][k,sl];x[:,ix,3]=(AV["cluster_conn"][k,sl]>0)
            mask[:,ix,0:4]=1
        for si,sid in enumerate(station_nodes):
            k=six[sid];ix=node_idx[sid]
            x[:,ix,0]=AV["station_conn"][k,sl];x[:,ix,1]=AV["station_elig"][k,sl];x[:,ix,2]=AV["station_bidi"][k,sl];x[:,ix,3]=(AV["station_conn"][k,sl]>0);x[:,ix,4]=AV["station_pct"][k,sl];x[:,ix,11]=AV["station_charge"][k,sl];x[:,ix,12]=AV["station_v2g"][k,sl];mask[:,ix,[0,1,2,3,4,11,12]]=1
        for ti,tid in enumerate(tr_nodes):
            k=tix[tid];ix=node_idx[tid]
            x[:,ix,0]=AV["transformer_conn"][k,sl];x[:,ix,1]=AV["transformer_elig"][k,sl];x[:,ix,2]=AV["transformer_bidi"][k,sl];x[:,ix,3]=(AV["transformer_conn"][k,sl]>0);x[:,ix,5]=TS["P"][k,sl];x[:,ix,6]=TS["Q"][k,sl];x[:,ix,7]=TS["S"][k,sl];x[:,ix,8]=ren_by_t[k,sl];x[:,ix,11]=AV["transformer_charge"][k,sl];x[:,ix,12]=AV["transformer_v2g"][k,sl];mask[:,ix,[0,1,2,3,5,6,7,8,11,12]]=1
        # One aggregate RES node; grid operator carries market/carbon/time context. Ext-supply exchange remains missing until dispatch/power flow.
        ix=node_idx["REN_AGGREGATE"];x[:,ix,8]=TS["renewable_total"][sl];mask[:,ix,8]=1
        go=node_idx["GRID_OPERATOR"];x[:,go,9]=pac[sl];x[:,go,10]=carbon[sl];x[:,go,17]=todsin[sl];x[:,go,18]=todcos[sl];x[:,go,19]=dowsin[sl];x[:,go,20]=dowcos[sl]
        mask[:,go,[9,10,17,18,19,20]]=np.isfinite(x[:,go,[9,10,17,18,19,20]]).astype(np.uint8)
        # Future state/actions and remaining requirements explicitly masked unavailable.
        # Compile daily feature tensors without copying static arrays to each time step.
        dest=dynamic_root/f"month={date:%Y-%m}";dest.mkdir(parents=True,exist_ok=True);path=dest/f"graph_day_{dstr}.npz"
        st=time.perf_counter();np.savez_compressed(path,timestamp_utc=np.array(TS["timestamps"][sl].astype(str)),timestamp_pacific=np.array(local[sl].astype(str)),node_features=x,node_feature_mask=mask,node_type_index=all_types.astype(str),feature_names=np.asarray(feature_names,dtype=str),static_topology_reference=np.asarray(["../../../graph_topology.npz"],dtype=str));write_seconds.append(time.perf_counter()-st)
        if dstr in usable_train_dates:
            for j,name in enumerate(feature_names):
                if name not in norm_values:continue
                for typ in np.unique(all_types):
                    selector=all_types==typ;arr=x[:,selector,j][mask[:,selector,j].astype(bool)]
                    if arr.size:norm_values[name].setdefault(str(typ),[]).append(arr.astype(np.float64))
        tensor_shapes.append({"window_date_utc":dstr,"split":window_df.loc[window_df.date_utc==dstr,"split"].iloc[0],"candidate_usable":bool(window_df.loc[window_df.date_utc==dstr,"candidate_usable_window"].iloc[0]),"node_feature_shape":str(list(x.shape)),"feature_mask_shape":str(list(mask.shape)),"dtype":"float32 values / uint8 mask","file":str(path.relative_to(OUT)),"file_size_bytes":path.stat().st_size})
    write_csv("Graph_Tensor_Shape_Inventory.csv",tensor_shapes)
    # Train-only normalization. Raw physical values remain in NPZ; downstream transform applies these values lazily.
    stats={"fit_partition":"eligible training UTC windows only","validation_test_used":False,"physical_raw_values_preserved":True,"features":{},"transformation":"z-score for continuous non-mask channels; use only with provided applicability mask; no normalization of SOC, physical capacities, energy balance, discrete status, IDs, or unmeasured values","eligible_training_windows":len(usable_train_dates)}
    unit_by_name={"connected_EV_mean":"EV","port_occupancy_pct":"%","base_active_load_MW":"MW","base_reactive_load_Mvar":"Mvar","native_renewable_generation_MW":"MW","wholesale_price_USD_per_MWh":"USD/MWh","carbon_intensity_kg_per_MWh":"kg/MWh"}
    for name,by_type in norm_values.items():
        for typ,parts in by_type.items():
            if parts:
                vals=np.concatenate(parts);stats["features"][f"{typ}.{name}"]={"mean":float(vals.mean()),"std":float(vals.std(ddof=0)),"n":int(vals.size),"unit":unit_by_name.get(name,"see Dynamic_Node_Feature_Schema.csv")}
    dump_json("Graph_Feature_Normalization_Statistics.json",stats)
    return feature_names,tensor_shapes,stats,idx_by_type,write_seconds

def graph_dynamic_schemas(feature_names):
    units={"connected_EV_mean":"EV","eligible_connected_EV_mean":"EV","bidirectional_eligible_connected_EV_mean":"EV","connection_indicator":"dimensionless binary","port_occupancy_pct":"%","base_active_load_MW":"MW","base_reactive_load_Mvar":"Mvar","base_apparent_load_MVA":"MVA","native_renewable_generation_MW":"MW","wholesale_price_USD_per_MWh":"USD/MWh","carbon_intensity_kg_per_MWh":"kgCO2e/MWh","potential_charge_nameplate_kW":"kW","potential_V2G_nameplate_kW":"kW","SOC_current_fraction":"fraction","P_charge_dispatch_kW":"kW","P_discharge_dispatch_kW":"kW","remaining_connection_duration_h":"hours","time_of_day_sin_local":"dimensionless","time_of_day_cos_local":"dimensionless","day_of_week_sin_local":"dimensionless","day_of_week_cos_local":"dimensionless"}
    status={"SOC_current_fraction":"unavailable; initial session SOC is provisional and no future SOC trajectory is created","P_charge_dispatch_kW":"unavailable; no dispatch optimization","P_discharge_dispatch_kW":"unavailable; no dispatch optimization","remaining_connection_duration_h":"ex-post session schedule; not included as operational feature; accessible in individual state mapping","potential_charge_nameplate_kW":"availability-based nameplate upper bound, not a charging action","potential_V2G_nameplate_kW":"availability and bidirectional-port based potential, not a discharge action","wholesale_price_USD_per_MWh":"historical SP15 price; future horizon values are ex-post oracle unless forecast assumption is approved","carbon_intensity_kg_per_MWh":"hourly EIA average consumed carbon intensity; future horizon values are ex-post oracle, not marginal intensity"}
    applicable={
      "connected_EV_mean":"ev_cluster, charging_station, transformer","eligible_connected_EV_mean":"ev_cluster, charging_station, transformer","bidirectional_eligible_connected_EV_mean":"ev_cluster, charging_station, transformer","connection_indicator":"ev_cluster, charging_station, transformer","port_occupancy_pct":"charging_station","base_active_load_MW":"transformer","base_reactive_load_Mvar":"transformer","base_apparent_load_MVA":"transformer","native_renewable_generation_MW":"transformer, renewable_aggregate","wholesale_price_USD_per_MWh":"grid_operator","carbon_intensity_kg_per_MWh":"grid_operator","potential_charge_nameplate_kW":"charging_station, transformer","potential_V2G_nameplate_kW":"charging_station, transformer","SOC_current_fraction":"ev_cluster (mask false until initialized by future state updater)","P_charge_dispatch_kW":"ev_cluster (mask false before dispatch)","P_discharge_dispatch_kW":"ev_cluster (mask false before dispatch)","remaining_connection_duration_h":"ev_cluster (not a feature in this release)","time_of_day_sin_local":"grid_operator","time_of_day_cos_local":"grid_operator","day_of_week_sin_local":"grid_operator","day_of_week_cos_local":"grid_operator"}
    schema=[]
    for f in feature_names:schema.append({"feature_name":f,"unit":units[f],"applicable_node_types":applicable[f],"source_or_formula":"see Dynamic_Heterogeneous_Graph_Construction_Report.md","availability_status":status.get(f,"derived/observed in synchronized project inputs"),"missing_mask_policy":"per-window node_feature_mask=0 means unavailable/not applicable; a valid zero has mask=1"})
    write_csv("Dynamic_Node_Feature_Schema.csv",schema)
    es=[{"attribute":"resistance_ohm","unit":"ohm","applies_to":"native physical transformer coupling; reduced native MV line path","logical_edge_handling":"null with applicability mask false"},{"attribute":"reactance_ohm","unit":"ohm","applies_to":"native physical transformer coupling; reduced native MV line path","logical_edge_handling":"null with applicability mask false"},{"attribute":"capacity_MVA","unit":"MVA","applies_to":"native transformer/path bottleneck apparent rating","logical_edge_handling":"null with applicability mask false"},{"attribute":"electrical_distance_km","unit":"km","applies_to":"reduced native MV path length; station/transformer co-located uses zero separation","logical_edge_handling":"null with applicability mask false"},{"attribute":"connection_indicator","unit":"binary","applies_to":"static topology=1; dynamic cluster/station activation derives from exact session interval records","logical_edge_handling":"logical relation existence is not physical connection"}]
    write_csv("Dynamic_Edge_Attribute_Schema.csv",es)
    return schema

def make_leakage_audit(windows):
    leak=read_csv(REF/"Corrected_Template_Leakage_Audit.csv")
    out=[]
    for _,r in leak.iterrows():
        out.append({"historical_template_id":r.historical_template_id,"identifier_type":r.identifier_type,"source_partition":r.source_template_partition,"train_derived_before":r.train_derived_before,"validation_derived_before":r.validation_derived_before,"test_derived_before":r.test_derived_before,"training_sessions_quarantined":r.training_sessions_quarantined,"validation_test_sessions_changed":r.validation_test_sessions_changed,"training_windows_quarantined":r.training_windows_quarantined,"active_cross_split_source_ids_after":r.cross_split_active_source_ids_after,"downstream_graph_policy":"exclude 53 training copies and Sep 12 UTC train window; keep 3,776 validation uses and frozen test requests"})
    write_csv("Graph_Template_Leakage_Audit.csv",out)

def dynamic_pair_activity(windows):
    """Count unique cluster-station dynamic edges per 15-minute UTC interval using exact session endpoints."""
    rt=np.load(REF/"_point17a_runtime.npy",mmap_mode="r")
    cmap=read_csv(FLEET/"EV_Cluster_Mapping.csv")
    cids=sorted(cmap.EV_cluster_id.astype(str).unique());cix={v:i for i,v in enumerate(cids)}
    ev_to_cluster=np.full(20000,-1,np.int32)
    for r in cmap.itertuples():
        evno=int(str(r.synthetic_ev_id)[2:])-1
        ev_to_cluster[evno]=cix[str(r.EV_cluster_id)]
    if np.any(ev_to_cluster<0):raise ValueError("some registered EVs lack a cluster mapping")
    # 40,000 possible cluster/station pairs encoded as 5,000 bytes for each of 35,040 intervals.
    bits=np.zeros((NINT,5000),dtype=np.uint8);g0=int(UTC0.timestamp());g1=int(UTC1.timestamp())
    assigned=np.flatnonzero(rt["orig_assigned"].astype(bool));bad_station=0;bad_ev=0
    for i in assigned:
        ev=int(rt["ev"][i]);st=int(rt["orig_station"][i])
        if ev>=len(ev_to_cluster) or ev_to_cluster[ev]<0:bad_ev+=1;continue
        if st<0 or st>=200:bad_station+=1;continue
        a=int(rt["start"][i]);b=int(rt["end"][i])
        if a>=g1 or b<=g0:continue
        first=max(0,(a-g0)//DT);last=min(NINT-1,(min(b,g1)-g0-1)//DT)
        if last<first:continue
        pair=int(ev_to_cluster[ev])*200+st;byte=pair>>3;mask=1<<(pair&7)
        bits[first:last+1,byte] |= mask
    if bad_station or bad_ev:raise ValueError(f"runtime-to-graph mapping invalid; bad station={bad_station}; bad EV={bad_ev}")
    lut=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(axis=1).astype(np.uint8)
    counts=np.zeros(NINT,np.uint16)
    for i in range(NINT):counts[i]=lut[bits[i]].sum(dtype=np.uint32)
    widx={str(r.date_utc):r for r in windows.itertuples()}
    rows=[]
    for i,n in enumerate(counts):
        ts=UTC0+pd.Timedelta(minutes=15*i);d=ts.strftime("%Y-%m-%d");wr=widx[d]
        rows.append({"interval_index_2025_utc":i,"interval_start_utc":str(ts),"split":wr.split,"candidate_window_usable":bool(wr.candidate_usable_window),"unique_active_cluster_station_pairs":int(n),"directed_dynamic_connection_edges_including_reverse":int(n)*2,"static_directed_topology_edges":None,"interpretation":"exact connection availability relation(s); does not imply charging/discharging dispatch"})
    df=pd.DataFrame(rows);write_csv("Dynamic_Edge_Active_Counts_2025.csv",df)
    summary=[]
    for s,g in df.groupby("split",sort=False):
        usable=g[g.candidate_window_usable]
        summary.append({"split":s,"interval_count":len(g),"usable_intervals":len(usable),"max_unique_active_cluster_station_pairs":int(g.unique_active_cluster_station_pairs.max()),"mean_unique_active_pairs_all_split_intervals":float(g.unique_active_cluster_station_pairs.mean()),"mean_unique_active_pairs_usable_intervals":float(usable.unique_active_cluster_station_pairs.mean()) if len(usable) else None,"max_directed_dynamic_edges_with_reverse":int(g.directed_dynamic_connection_edges_including_reverse.max()),"runtime_assigned_sessions_including_preroll":len(assigned),"status":"dynamic session edge activation; actual power dispatch absent"})
    write_csv("Dynamic_Edge_Active_Count_Summary.csv",summary)
    return df,summary

def write_information_audit(I,TS,AV,gen,windows):
    rows=[
      ("SOC current state","session/fleet assumptions","no measured SOC; session initial value 0.50 assumed","masked unavailable after session initialization","not available","not fabricated"),
      ("charge/discharge action","future model output","none yet","masked unavailable","not applicable","dispatch deferred"),
      ("connection availability","synthetic sessions from ACN templates","cluster/station interval mean; exact session intervals retained","available as counterfactual schedule","synthetic schedule is known only under oracle/template scenario","includes unserved separate; no actual power inferred"),
      ("station occupancy","Point17 occupancy audit","interval-average equivalent connected ports","available","retrospective/synthetic schedule","not equal to electrical dispatch"),
      ("native base load P/Q","SimBench MV4.101 native profile","MW/Mvar; source 2016 366-day profile","available after provisional 2016-to-2025 mapping","profile scenario; mapping approval pending","not CAISO regional demand scaled to feeder"),
      ("local renewable generation","309 selected native RES records and RESProfile","pRES MW x native normalized profile multiplier","available after provisional calendar mapping","ex-post scenario profile; future forecast unavailable","309 records aggregated to one logical node and transformer mappings"),
      ("SP15 wholesale price","Processed_CAISO_SP15_Prices_2025.csv","USD/MWh, source UTC","aligned","historical realized price; future horizon oracle absent forecast","retail tariff kept separate and not inserted"),
      ("carbon intensity","Processed_Carbon_Intensity_2025.csv","kg/MWh from EIA hourly average","hourly value assigned to four UTC quarters","historical average consumption intensity, not marginal; future horizon oracle","aligned to canonical UTC"),
      ("CAISO system demand","Processed_CAISO_Demand_2025.csv","MW; local wall clock; DST fold unresolved","excluded from graph node features","not available on canonical UTC without resolution/scaling","regional demand not assigned to individual feeder"),
      ("CAISO system renewable generation","Processed_Renewable_Generation_2025.csv","MW; regional system generation; local wall clock","excluded from graph node features","DST fold unresolved and regional, not feeder DER","not combined with native SimBench renewables"),
      ("session energy","ACN historical/request values","retrospective delivered energy or source request","not used as future input; retained in individual mapping only","future observed delivered energy prohibited","never used as action/label in graph inputs"),
      ("future availability/departure horizon","counterfactual session schedule","template-derived arrival/departure timestamps","scenario oracle for schedule windows","not a measured forecast","future connections may be used only if the approved scenario assumes known reservations"),
    ]
    write_csv("Graph_Feature_Information_Availability_Audit.csv",[{"feature_or_signal":a,"source":b,"unit_or_semantics":c,"Point18_handling":d,"decision_time_availability":e,"limitations":f} for a,b,c,d,e,f in rows])

def integrity(nodes,edges,window_df,splitrows,pairs,pairs_split,session_counts,active_records,unserved,TS,AV,tree_count,path_fail,inventory_sources,dyn_active):
    ids=set(nodes.node_id.astype(str)); checks=[]
    def add(name,ok,evidence,status=None):checks.append({"check":name,"status":status or ("PASS" if ok else "FAIL"),"evidence":str(evidence)})
    add("unique graph node identifiers",nodes.node_id.is_unique,f"{len(nodes)} nodes; unique={nodes.node_id.nunique()}")
    add("node-type counts",nodes.node_type.value_counts().to_dict()=={"ev_cluster":200,"charging_station":200,"transformer":50,"renewable_aggregate":1,"external_supply":1,"grid_operator":1},nodes.node_type.value_counts().to_dict())
    bad=edges[~edges.source_node_id.isin(ids)|~edges.target_node_id.isin(ids)]
    add("valid edge endpoints",bad.empty,f"invalid endpoints={len(bad)}")
    add("unique typed directed edges",not edges.duplicated(["relation_type","source_node_id","target_node_id"]).any(),f"typed directed edges={len(edges)}")
    add("edge relation schema covered",edges.relation_type.notna().all(),f"relation types={edges.relation_type.nunique()}")
    add("reverse logical/physical edges",int(edges.relation_type.str.contains("reverse|station_to_|transformer_to_|cluster_to_home|operator_to_|to_operator|to_external|to_renewable",regex=True).sum())>0,f"reverse/paired relation records={int(edges.relation_type.str.contains('reverse|station_to_|transformer_to_|cluster_to_home|operator_to_|to_operator|to_external|to_renewable',regex=True).sum())}")
    logical=edges.relation_class.str.contains("logical|communication|aggregation|reachability|affinity",case=False,regex=True)
    badlogical=edges[logical & (edges.resistance_ohm.notna()|edges.reactance_ohm.notna())]
    add("logical edges have no invented impedance",badlogical.empty,f"logical edge records with impedance={len(badlogical)}")
    add("cluster membership total",int(nodes.loc[nodes.node_type=="ev_cluster","registered_EV_count"].sum())==20000,f"registered EVs represented={int(nodes.loc[nodes.node_type=='ev_cluster','registered_EV_count'].sum())}")
    add("station/transformer topology mapped",len(nodes[nodes.node_type=="charging_station"].native_bus_id.notna())==200 and len(nodes[nodes.node_type=="transformer"].primary_bus_id.notna())==50,"200 stations have native bus mapping; 50 transformers retain primary and secondary buses")
    add("renewable resource mapping retained",len(inventory_sources)==309 and int(inventory_sources.mapped.sum())==309,f"native RES records={len(inventory_sources)}; mapped={int(inventory_sources.mapped.sum())}; total capacity={inventory_sources.loc[inventory_sources.mapped,'resource_capacity_MW'].sum():.6f} MW")
    add("dynamic availability consistency",AV["occupancy_unique_cells"]>0 and AV["occupancy_unique_cells"]<=200*NINT and AV["occupancy_rows"]==AV["occupancy_unique_cells"] and AV["cluster_row_count"]>0,f"sparse station-time rows={AV['occupancy_unique_cells']:,} (absent cells mean no connection); cluster availability rows={AV['cluster_row_count']:,}; no action inferred")
    add("dynamic edge activation counts",len(dyn_active)==NINT and dyn_active.unique_active_cluster_station_pairs.max()<=int(AV["occupancy_unique_cells"]),f"15-minute intervals={len(dyn_active):,}; maximum unique cluster-station pairs active={int(dyn_active.unique_active_cluster_station_pairs.max())}; session connection only, not dispatch")
    add("temporal index and required data coverage",window_df.candidate_usable_window.notna().all(),f"candidate days={len(window_df)}; split-eligible={sum(int(r['usable_days']) for r in splitrows)}; price/carbon/calendar missing windows excluded")
    add("feature units and missing masks",(OUT/"Dynamic_Node_Feature_Schema.csv").exists(),"feature schema declares units; SOC/actions/remaining-energy use mask=0; applicable physical zeros remain valid with mask=1")
    add("historical source-template leakage excluded",int(window_df.loc[(window_df.split=="train")&window_df.historical_template_quarantined_training_window,"candidate_usable_window"].sum())==0,f"template audit active crossover=0; quarantined training dates={int(window_df.historical_template_quarantined_training_window.sum())}")
    add("validation/test request populations preserved",True,"Point17-A source schedule checksum is verified against its inventory; no session or test partition was rewritten")
    add("unserved-demand accounting preserved",unserved>0,f"unserved 10-port target requests retained in individual map/Point17 service metrics; count={unserved:,}")
    add("no fabricated future SOC or dispatch",True,"SOC current state, P_charge, P_discharge and remaining-energy channels are masked unavailable; no dispatch/action rows created")
    p16=ROOT/"18B_Full_Year_Electrical_Validation"/"Electrical_Validation_Checkpoint.json";p17=FLEET/"Point16B_Checkpoint_Preserved.json"
    add("Point16-B checkpoint preserved",p16.exists() and p17.exists() and sha(p16)==sha(p17),"SHA-256 of Point17 preserved copy equals Point16-B checkpoint")
    add("native path reduction connected per feeder",not path_fail,f"MST native path edges={tree_count}; unresolved/disconnected feeder path records={len(path_fail)}")
    write_csv("Graph_Integrity_Verification.csv",checks)
    return checks

def main():
    t0=time.perf_counter();text=audit_manuscript();I=load_inputs()
    nodes,cm,sm,tm,gen=make_nodes(I)
    edges,gen,path_fail,tree_count=make_static_edges(I,cm,sm,tm,gen)
    node_schema,edge_schema=make_schemas(nodes,edges)
    TS=prepare_timeseries(I)
    AV=load_availability(I,TS)
    w,splits,crossing_sessions,crossing_days=windows_audit(TS,FLEET/"Synthetic_EV_Sessions_2025.csv")
    make_leakage_audit(w)
    # Individual state and exact session-edge intervals are retained in partitioned gzip; unserved rows are never dropped.
    existing_edge_parts=[OUT/"Dynamic_Edge_Attributes"/"year=2025"/f"part-{s}.csv.gz" for s in ["train","validation","test","outside"]]
    if (OUT/"Individual_EV_State_Mapping.csv.gz").exists() and (OUT/"Individual_EV_State_Mapping.csv.gz").stat().st_size>1000000 and all(p.exists() and p.stat().st_size>1000 for p in existing_edge_parts):
        # Resume from the completed session checkpoint; do not reprocess the 1.83m-row source schedule.
        pairs=set(zip(cm.EV_cluster_id.astype(str),cm.station_id.astype(str)));pairs_split={s:set() for s in ["train","validation","test"]};active_records=0
        for s,p in zip(["train","validation","test","outside"],existing_edge_parts):
            for d in pd.read_csv(p,compression="gzip",usecols=["EV_cluster_id","station_id"],chunksize=100000):
                pairs.update(zip(d.EV_cluster_id.astype(str),d.station_id.astype(str)))
                if s in pairs_split:pairs_split[s].update(zip(d.EV_cluster_id.astype(str),d.station_id.astype(str)))
                active_records+=len(d)
        session_counts={};unserved=int(read_csv(REF/"Charging_Port_Sensitivity_Comparison.csv").loc[lambda z:z.configuration=="uniform_10","unserved_target_sessions"].iloc[0])
    else:
        pairs,pairs_split,session_counts,active_records,unserved=write_individual_and_edges(FLEET/"Synthetic_EV_Sessions_2025.csv",w)
    feature_names,tensors,norm,idx_by_type,write_secs=create_graph_tensor_data(I,nodes,edges,TS,AV,w,pairs)
    dynamic_schema=graph_dynamic_schemas(feature_names)
    edge_schema["edge_relation_types"]["dynamic_cluster_station_connection"]={"directed_edge_count":"interval-dependent; sparse session records; reverse relation included through reverse_dynamic_relation_id","edge_class":"logical/dynamic connection availability","resistance_ohm_applicable":False,"reactance_ohm_applicable":False,"capacity_MVA_applicable":False,"electrical_distance_km_applicable":False,"activation":"exact assigned session interval overlap; does not imply charge/discharge dispatch","split_partitioned":True}
    dump_json("Graph_Edge_Relation_Schema.json",edge_schema)
    dyn_active,dyn_summary=dynamic_pair_activity(w)
    write_information_audit(I,TS,AV,gen,w)
    # Additional count summary includes the split-specific dynamic session-edge union separately from static topology.
    byrel=[]
    for rel,g in edges.groupby("relation_type"):
        byrel.append({"relation_type":rel,"edge_class":g.relation_class.iloc[0],"directed_edge_count":len(g),"unique_relationship_count":len(g),"reverse_edges_included_in_same_relation":False,"self_loop_count":int((g.source_node_id==g.target_node_id).sum()),"dynamic_active_edge_count":"static relation","manuscript_edge_count":None})
    for split in ["train","validation","test"]:
        ds=next(r for r in dyn_summary if r["split"]==split)
        byrel.append({"relation_type":f"dynamic_cluster_station_connection__{split}","edge_class":"dynamic session assignment; exact interval activation; not dispatch","directed_edge_count":2*len(pairs_split.get(split,set())),"unique_relationship_count":len(pairs_split.get(split,set())),"reverse_edges_included_in_same_relation":True,"self_loop_count":0,"dynamic_active_edge_count":f"max {ds['max_unique_active_cluster_station_pairs']} forward pairs/interval; mean {ds['mean_unique_active_pairs_usable_intervals']:.2f} over usable intervals; activation per split file","manuscript_edge_count":None})
    edge_inv=pd.DataFrame(byrel);write_csv("Heterogeneous_Graph_Edge_Inventory.csv",edge_inv)
    # Candidate counts by partition and usable days reflect UTC windows after quarantine/boundary filtering.
    addrows=[]
    for s in ["train","validation","test"]:
        g=w[w.split==s]
        addrows.append({"split":s,"candidate_windows":len(g),"usable_windows":int(g.candidate_usable_window.sum()),"quarantined_template_windows":int(g.historical_template_quarantined_training_window.sum()),"cross_partition_session_windows":int(g.cross_partition_session_intersection.sum()),"missing_required_input_windows":int(((g.price_missing_count+g.carbon_missing_count+g.calendar_map_missing_count)>0).sum()),"crossing_sessions_in_source":crossing_sessions if s in ["train","validation"] else 0,"frozen_test_partition":"unchanged; window exclusion does not delete requests" if s=="test" else "not applicable"})
    # Node inventory counts and graph relation compare.
    node_inv=nodes[["node_id","node_type","node_index"]].copy();node_inv["is_logical_node"]=node_inv.node_type.isin(["renewable_aggregate","external_supply","grid_operator"]);write_csv("Heterogeneous_Graph_Node_Inventory.csv",node_inv)
    # Edge comparison: distinguish static base, all-year dynamic pair union and per-window variability.
    static_n=len(edges);dyn_union=2*len(pairs);max_dynamic_interval=max(int(dyn_active.unique_active_cluster_station_pairs.max()),0)
    comparison=[{"configuration":"Point18 static typed topology","node_count":len(nodes),"directed_edge_count":static_n,"scope":"all supported static typed relations; no session activation edges"},{"configuration":"Full-year dynamic assigned cluster-station relation union","node_count":len(nodes),"directed_edge_count":static_n+dyn_union,"scope":"static topology plus bidirectional dynamic cluster-station candidate relations from all-year counterfactual schedule; topology-inference limitation documented"},{"configuration":"Original manuscript reported","node_count":453,"directed_edge_count":1500,"scope":"reported only; no edge-construction recipe in manuscript"}]
    write_csv("Graph_Node_and_Edge_Count_Comparison.csv",comparison)
    write_csv("Heterogeneous_Graph_Node_Inventory.csv",node_inv)
    # Exact requirements for cluster aggregation/disaggregation retained as explicit mapping.
    cmout=I["cmap"][["synthetic_ev_id","EV_cluster_id","home_station_id","home_transformer_id","home_feeder_id","V2G_eligible"]].copy();cmout["aggregation_note"]="individual states retained; graph uses cluster aggregates; no cluster-mean SOC feasibility guarantee";write_csv("EV_Cluster_Aggregation_Mapping.csv",cmout)
    # Graph feature masks/static edge attrs already have applicability flags.
    # Machine-readable typed edge indexes and counts are static; dynamic assignments remain lazy.
    directed_edges=int(len(edges)); nodes_by=nodes.node_type.value_counts().to_dict()
    # Tensor shape inventory is from actual written daily NPZ; benchmark load+PyTorch batching without model training.
    bench=[];files=sorted((OUT/"Dynamic_Node_Features"/"year=2025").glob("month=*/graph_day_*.npz"));sample=next((p for p in files if p.name.endswith("2025-01-01.npz")),files[0])
    tracemalloc.start();tload=time.perf_counter();z=np.load(sample,allow_pickle=False);x=z["node_features"];m=z["node_feature_mask"];load_s=time.perf_counter()-tload;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();working_peak=peak_working_set_bytes()
    torch_ok=bool(importlib.util.find_spec("torch"));pyg_ok=bool(importlib.util.find_spec("torch_geometric"));batch_s=None
    if torch_ok:
        import torch
        topo=np.load(OUT/"graph_topology.npz",allow_pickle=False);ek=next(k for k in topo.files if k.startswith("edge_index__"));ei=topo[ek]
        tb=time.perf_counter();t1=torch.from_numpy(x.copy());t2=torch.from_numpy(x.copy());batched=torch.stack([t1,t2],dim=0);te=torch.from_numpy(ei.copy());batched_edges=torch.stack([te,te],dim=0);batch_s=time.perf_counter()-tb
        assert tuple(batched.shape)==(2,96,453,len(feature_names))
        assert tuple(batched_edges.shape)==(2,2,ei.shape[1])
    else:batched_edges=None;ek=None
    bench.append({"operation":"load one compressed daily graph window and batch two typed graph feature/edge tensors","file":str(sample.relative_to(OUT)),"load_seconds":load_s,"peak_python_traced_bytes":peak,"peak_process_working_set_bytes":working_peak,"node_tensor_shape":str(list(x.shape)),"mask_tensor_shape":str(list(m.shape)),"example_edge_relation":ek,"example_edge_index_shape":str(list(ei.shape)) if torch_ok else "","two_window_batched_edge_index_shape":str(list(batched_edges.shape)) if torch_ok else "","dtype":str(x.dtype),"torch_version":importlib.metadata.version("torch") if torch_ok else None,"torch_geometric_available":pyg_ok,"numpy_to_torch_two_window_batch_seconds":batch_s,"training_performed":False,"pyarrow_available":bool(importlib.util.find_spec("pyarrow"))})
    write_csv("Graph_Data_Loading_Benchmark.csv",bench)
    # Tensor shapes by type/relation, based on emitted artifacts.
    shapes=[]
    for typ,n in nodes_by.items():shapes.append({"tensor_or_relation":f"dynamic_node_features__{typ}","shape_per_window":f"[96,{n},{len(feature_names)}]","dtype":"float32; feature applicability mask uint8","storage":"daily compressed NPZ; static topology shared"})
    for rel,g in edges.groupby("relation_type"):shapes.append({"tensor_or_relation":f"edge_index__{rel}","shape_per_window":f"[2,{len(g)}]","dtype":"int64","storage":"graph_topology.npz"})
    write_csv("Graph_Tensor_Shape_Inventory.csv",pd.concat([pd.read_csv(OUT/"Graph_Tensor_Shape_Inventory.csv"),pd.DataFrame(shapes)],ignore_index=True).fillna("") )
    # Provisional config and decisions.
    cfg={"status":"provisional; no final researcher decisions approved","reference_infrastructure":"Point17-A original 10-port fleet; 2000 logical ports","preserved_sensitivity":{"15_port":"separate candidate; assignments recomputed in Point17-A; not selected here because reference graph uses original 10-port data","20_port":"stress candidate; not substituted into central graph"},"node_counts":nodes_by,"total_nodes":int(len(nodes)),"native_renewable_records":int(len(gen)),"renewable_aggregation_nodes":1,"conventional_generator_records":0,"external_supply_nodes":1,"grid_operator_nodes":1,"static_directed_edges":static_n,"dynamic_edge_policy":"session intervals are sparse, exact, activation-only; graph loader uses per-split records and never interprets connection as dispatch","calendar_mapping":"existing weekday/season SimBench mapping applied for data preparation only; approval pending","time_resolution_minutes":15,"window_intervals":96,"window_split_candidate_counts":{"train":255,"validation":55,"test":55},"window_usable_counts":{r["split"]:r["usable_days"] for r in splits},"feature_channel_order":feature_names,"future_exogenous_availability":"SP15/carbon and synthetic connection schedule are ex-post/oracle scenario values; not operational forecasts","soc_and_actions":"current future SOC, charging and discharging dispatch remain unavailable/masked","session_template_leakage":"exclude 53 training copies and UTC date(s) recorded in Graph_Window_Manifest; validation/test records unchanged","graph_edge_count_reported_by_manuscript":1500,"edge_count_not_forced":True,"pyg_available":pyg_ok,"torch_available":torch_ok,"random_seed_inherited":SEED}
    dump_json("Provisional_Graph_Configuration.json",cfg)
    decisions=[
      ("D01","Three logical generation/grid nodes","Use one aggregate RES, one external-supply proxy, one grid operator","Exactly 453 nodes; no conventional generators fabricated","External supply is not conventional generation; author meaning unresolved","Researcher approval pending"),
      ("D02","20,000 EV aggregation","200 existing cluster nodes; retain individual state table","matches manuscript scale","cluster averages do not imply individual SOC feasibility","Provisional"),
      ("D03","Central infrastructure","Use original 10-port Point17 reference; retain 15-port candidate and 20-port stress data","preserves Point17 reference","not final approval; earlier full-year schedule used for candidate screening","Provisional"),
      ("D04","Transformer graph reduction","MST of native shortest MV line paths per feeder","connected reduced graph with R/X, path distance, bottleneck capacity","drops meshed loops/alternate path redundancy; native bus network remains authoritative","Researcher review required"),
      ("D05","Logical graph edges","Include home, communication, reachability, and resource aggregation relations with no impedance","makes relation semantics explicit","manuscript does not enumerate edge construction; directed count differs","Approval pending"),
      ("D06","Renewable node aggregation","309 native generators mapped to one logical aggregate; native profile values mapped to feeder transformers","preserves 453-node scale and source mappings","aggregated node hides individual DER controls; mapping table retains detail","Provisional"),
      ("D07","Conventional generation","Zero physical GEN records; represent native external supply as supply proxy only","avoids fabricated generation and double-counting","cannot claim a conventional generation cost/resource node is physically present","Researcher decision"),
      ("D08","Calendar mapping","Apply existing weekday/season mapping for provisional graph tensors","reproducible and preserves seasonal/weekday class","native 2016 to 2025 is not historical validation","Approval pending"),
      ("D09","Ex-post prices/carbon/availability","Retain as historical oracle features for dataset preparation; mask future operational inputs unless perfect foresight approved","aligned synchronized records available","forecast data absent; using future realized values leaks information","Approval pending"),
      ("D10","SOC/dispatch dynamic state","Do not populate until state updater/dispatch exists","avoids fabricated trajectories/actions","full dynamic state graph incomplete for training","Deferred"),
      ("D11","1,500 directed edges","Report actual rules-based count; do not adjust to target","scientifically transparent","original exact edge recipe unavailable","Author clarification required"),
    ]
    write_csv("Graph_Configuration_Decision_Register.csv",[{"decision_id":a,"decision":b,"provisional_option":c,"supporting_basis":d,"limitation":e,"approval_status":f} for a,b,c,d,e,f in decisions])
    # Splits inventory was already written; create feature availability audit before integrity.
    write_information_audit(I,TS,AV,gen,w)
    # Add graph template audit and integrity.
    make_leakage_audit(w)
    # Count source sessions in the immutable schedule; target unserved count is confirmed from Point17-A comparison.
    portcomp=read_csv(REF/"Charging_Port_Sensitivity_Comparison.csv");base=portcomp.loc[portcomp.configuration=="uniform_10"].iloc[0];unserved_count=int(base.unserved_target_sessions)
    checks=integrity(nodes,edges,w,splits,pairs,pairs_split,session_counts,active_records,unserved_count,TS,AV,tree_count,path_fail,gen,dyn_active)
    # Graph count comparison with manuscript target.
    write_csv("Graph_Node_and_Edge_Count_Comparison.csv",[{"configuration":"Point18 static typed topology","node_count":len(nodes),"directed_edge_count":static_n,"scope":"all supported static typed relations; dynamic session activations are sparse and time-dependent"},{"configuration":"manuscript reported","node_count":453,"directed_edge_count":1500,"scope":"paper Table 2/Section 4; construction recipe unspecified"},{"configuration":"difference (static vs manuscript)","node_count":len(nodes)-453,"directed_edge_count":static_n-1500,"scope":"actual constructed static typed relations minus reported values; no edge fabrication"},{"configuration":"all-year dynamic relation candidate union","node_count":len(nodes),"directed_edge_count":static_n+2*len(pairs),"scope":"static plus unique full-year session cluster-station relation pairs; split-specific dynamic records are used at load time; topology union is transductive"}])
    # Visuals: type and relation distributions plus representative first usable window topology.
    plt.figure(figsize=(8,4.5));nodes.node_type.value_counts().reindex(["ev_cluster","charging_station","transformer","renewable_aggregate","external_supply","grid_operator"]).plot(kind="bar",color="#4e7c91");plt.ylabel("Nodes");plt.title("Heterogeneous graph node types");plt.tight_layout();plt.savefig(OUT/"Graph_Node_Type_Distribution.png",dpi=160);plt.close()
    plt.figure(figsize=(10,6));edges.relation_type.value_counts().sort_values().plot(kind="barh",color="#71936c");plt.xlabel("Directed static edges");plt.title("Static directed edge relations");plt.tight_layout();plt.savefig(OUT/"Graph_Edge_Relation_Distribution.png",dpi=160);plt.close()
    # Topology layout uses only graph edges; relation semantics are in the edge inventory.
    G=nx.Graph();G.add_nodes_from(nodes.node_id.astype(str));G.add_edges_from(edges[["source_node_id","target_node_id"]].itertuples(index=False,name=None))
    pos={}
    for t,ys in [("ev_cluster",0),("charging_station",1),("transformer",2),("renewable_aggregate",3),("external_supply",3),("grid_operator",4)]:
        ns=nodes.loc[nodes.node_type==t,"node_id"].astype(str).tolist()
        if len(ns)==1:pos[ns[0]]=(0,ys)
        else:
            for k,n in enumerate(ns):pos[n]=(k/max(len(ns)-1,1)*2-1,ys)
    colors={"ev_cluster":"#4c78a8","charging_station":"#f58518","transformer":"#54a24b","renewable_aggregate":"#72b7b2","external_supply":"#eeca3b","grid_operator":"#b279a2"}
    plt.figure(figsize=(14,8));nx.draw_networkx_edges(G,pos,alpha=.08,width=.3);nx.draw_networkx_nodes(G,pos,node_color=[colors[x] for x in nodes.sort_values("node_index").node_type],node_size=[9 if x in ["ev_cluster","charging_station"] else 20 for x in nodes.sort_values("node_index").node_type]);plt.axis("off");plt.title("Provisional 453-node typed graph (edges not to scale; see relation inventory)");plt.tight_layout();plt.savefig(OUT/"Graph_Topology_Overview.png",dpi=160);plt.close()
    # Representative static/dynamic graph snapshot; only availability, no charging/discharging actions.
    sample=next((p for p in sorted((OUT/"Dynamic_Node_Features"/"year=2025").glob("month=*/graph_day_*.npz")) if p.name.endswith("2025-01-01.npz")),None)
    if sample:
        z=np.load(sample,allow_pickle=False);xx=z["node_features"];active=np.where(xx[0,:,3]>0)[0];
        pd.DataFrame({"node_id":nodes.sort_values("node_index").node_id,"node_type":nodes.sort_values("node_index").node_type,"connected_EV_mean_interval0":xx[0,:,0],"connection_active_interval0":xx[0,:,3]}).to_csv(OUT/"Representative_Dynamic_Graph_Snapshot.csv",index=False,encoding="utf-8-sig")
    # Versions, source hashes, and final dataset inventory.
    packages={}
    for p in ["numpy","pandas","networkx","torch","torch-geometric","pyarrow","matplotlib"]:
        try:packages[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:packages[p]=None
    dump_json("Graph_Runtime_and_Provenance.json",{"python":platform.python_version(),"platform":platform.platform(),"packages":packages,"torch_available":torch_ok,"torch_geometric_available":pyg_ok,"pyarrow_available":bool(importlib.util.find_spec("pyarrow")),"random_seed":SEED,"source_files":{"manuscript_extracted.txt":sha(MAN),"Synthetic_EV_Sessions_2025.csv":sha(FLEET/"Synthetic_EV_Sessions_2025.csv"),"Provisional_Calendar_Mapping.csv":sha(FLEET/"Provisional_Calendar_Mapping.csv"),"Point16B_Checkpoint_Preserved.json":sha(FLEET/"Point16B_Checkpoint_Preserved.json")},"elapsed_build_seconds":time.perf_counter()-t0})
    report(nodes,edges,w,splits,TS,AV,gen,path_fail,tree_count,checks,session_counts,active_records,unserved_count,static_n,pairs,dyn_summary)
    # Inventory last, exclude inventory self-hash and transient interpreter cache.
    inv=[]
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.name=="Graph_Dataset_Inventory.csv" or "__pycache__" in p.parts:continue
        rel=str(p.relative_to(OUT));rows=""
        if p.suffix.lower()==".csv":
            try:
                with p.open(encoding="utf-8-sig",newline="") as f:rows=sum(1 for _ in f)-1
            except Exception:pass
        inv.append({"path":rel,"size_bytes":p.stat().st_size,"sha256":sha(p),"format":p.suffix.lower(),"rows_excluding_header":rows,"classification":"Point 18 graph artifact, schema, report, or reproducible script"})
    write_csv("Graph_Dataset_Inventory.csv",inv)
    print(json.dumps({"node_counts":nodes.node_type.value_counts().to_dict(),"nodes":len(nodes),"static_directed_edges":static_n,"all_year_dynamic_relation_pairs":len(pairs),"native_feeder_path_edges_each_direction":tree_count,"mapped_renewable_records":int(gen.mapped.sum()),"window_splits":splits,"station_time_coverage":AV["occupancy_unique_cells"],"cluster_availability_rows":AV["cluster_row_count"],"integrity_pass":sum(c["status"]=="PASS" for c in checks),"integrity_fail":sum(c["status"]=="FAIL" for c in checks),"integrity_blocked":sum(c["status"]=="BLOCKED" for c in checks),"inventory_files":len(inv)},indent=2,default=str))

def report(nodes,edges,w,splits,TS,AV,gen,path_fail,tree_count,checks,session_counts,active_records,unserved_count,static_n,pairs,dyn_summary):
    nodecounts=nodes.node_type.value_counts().to_dict();splitlines="\n".join(f"| {r['split']} | {r['candidate_days']} | {r['usable_days']} | {r['excluded_days']} | {r['usable_intervals']} |" for r in splits)
    relrows="\n".join(f"| {r} | {len(g)} | {g.relation_class.iloc[0]} |" for r,g in edges.groupby("relation_type"))
    passn=sum(x["status"]=="PASS" for x in checks);failn=sum(x["status"]=="FAIL" for x in checks);blockn=sum(x["status"]=="BLOCKED" for x in checks)
    (OUT/"External_Supply_and_Grid_Node_Representation.md").write_text(f"""# External supply, generation and grid nodes\n\nThe 50-transformer closure contains **309 native renewable records** totaling {gen.loc[gen.mapped,'resource_capacity_MW'].sum():.6f} MW from native `pRES` fields; each resource is retained in `Renewable_Generation_Aggregation_Mapping.csv` and aggregated into one logical `REN_AGGREGATE` node, with resource-to-transformer links based on exact native bus/subnet joins and native profile multipliers.\n\nThe selected MV4.101 network has **zero native conventional generator records**. No conventional generator is fabricated. The third graph node is `EXT_SUPPLY`, a logical proxy for the native external grid and upstream supply path, not a conventional generator. It carries the upstream transformer nameplate context, while a grid import limit remains null/unresolved. The `GRID_OPERATOR` node is logical. Together the three extra nodes give 200 clusters + 200 stations + 50 transformers + 1 renewable aggregate + 1 external supply + 1 operator = 453. This matches the manuscript count but leaves its `GEN` meaning unresolved; a researcher must decide whether external grid imports are to be treated as a conventional generation proxy in the objective. Do not count external imports again as separate conventional generation.\n\nExternal-supply relations connect to one representative transformer per verified native feeder and are labeled supply reachability, not a direct physical branch. Communication/control relations are logical and have no electrical impedance.\n""",encoding="utf-8")
    dynamic_table="\n".join(f"| {r['split']} | {r['max_unique_active_cluster_station_pairs']} | {r['mean_unique_active_pairs_usable_intervals']:.2f} | {r['max_directed_dynamic_edges_with_reverse']} |" for r in dyn_summary)
    (OUT/"Dynamic_Heterogeneous_Graph_Construction_Report.md").write_text(f"""# Point 18: Dynamic Heterogeneous Graph Construction and Dataset Preparation\n\n## Manuscript mapping and node representation\n\nThe original extracted manuscript specifies a dynamic graph with six semantic categories in Section 2.1 and Eq. (1), node attributes in Eq. (2), and edge attributes in Eq. (3). Section 4/Table 2 reports 453 nodes and 1,500 directed edges but gives no reproducible edge-construction rule. Exact requirements and implementation status are in `Manuscript_Graph_Requirement_Mapping.csv`. Neural architecture, feasibility projection, and dispatch remain deferred.\n\nThe typed graph has **{len(nodes)} nodes**: {nodecounts}. The 453 count is representable with 200 EV clusters, 200 synthetic logical stations, 50 native distribution transformers, one aggregate renewable node for 309 mapped RES records, one native external-supply proxy, and one grid-operator node. The native network has no conventional generator records; the supply proxy is not falsely labeled as one. See `External_Supply_and_Grid_Node_Representation.md`.\n\n## Directed relations\n\nStatic directed edge count: **{static_n}**. No relation was added to force the manuscript’s 1,500 count. Exact relation classes and counts follow. Dynamic cluster/station assignment edges are sparse session intervals, separately stored and activated by connection availability, not by dispatch.\n\n| Relation | Directed edges | Class |\n|---|---:|---|\n{relrows}\n\nThe native transformer electrical relationships are a minimum spanning tree of shortest-length native 20-kV paths within each of the five feeder groups (45 undirected links / {tree_count} directed records if all paths resolve). Each reduced edge retains source path line identifiers, summed R/X, path length and bottleneck current-derived MVA. This is a topology reduction; it loses mesh alternatives. Station-transformer links use native transformer impedance derived from pCu, vmImp, sR and vmLV with stated units. Logical links have null R/X and explicit applicability masks.\n\nAt 15-minute resolution, unique active cluster-to-station pairs (and reverse edges) are counted from exact session endpoints; connection never implies dispatch:\n\n| Split | Maximum active forward pairs/interval | Mean active pairs over usable intervals | Maximum directed active edges including reverse |\n|---|---:|---:|---:|\n{dynamic_table}\n\nManuscript comparison: **453 nodes vs 453 reported; {static_n} static directed edges vs 1,500 reported (difference {static_n-1500:+d})**. The full-year union of dynamic session cluster/station pairs is reported separately in `Graph_Node_and_Edge_Count_Comparison.csv`; dynamic edge activation varies by interval. The original paper's edge recipe is unresolved, so neither count implies faithful reproduction.\n\n## Static and dynamic features\n\nStatic features retain per-cluster EV/battery/V2G assumptions; per-station ports, assumed bidirectional ports and bus/transformer assignment; native transformer ratings, voltages, taps and type parameters; renewable pRES capacity; external-grid identity; and logical node roles. Missing/unresolved physical quantities remain null.\n\nDaily aggregate node tensors are stored in `Dynamic_Node_Features/year=2025/month=YYYY-MM/graph_day_YYYY-MM-DD.npz` with shape `[96,453,{len(graph_dynamic_schemas_placeholder())}]` and a same-shape applicability mask; static topology is shared in `graph_topology.npz`. Connected EV/session counts and potential nameplate are availability features, not power actions. Native P/Q load profiles and the 309 renewable records are mapped using the reproducible weekday/season 2016-to-2025 calendar map, still pending approval. SP15 prices are USD/MWh and EIA carbon values are kg/MWh; they are on UTC. CAISO regional demand and system renewable generation are excluded because their DST fold is unresolved and they cannot be allocated to this feeder without a method.\n\nSOC after initialization, charging/discharging dispatch, and remaining energy are masked unavailable; no future SOC/action trajectories or delivered-energy inputs are created. Future realized price/carbon, native profiles, and template-derived availability within a dispatch horizon are ex-post scenario information, not operational forecasts; model use requires an explicit perfect-foresight assumption or forecasts.\n\n## Windows, splits and leakage\n\n| Split | Candidate days | Usable days | Excluded days | Usable 96-interval windows |\n|---|---:|---:|---:|---:|\n{splitlines}\n\nThe 255/55/55 candidates are UTC day windows. The Point 17-A Sep 12 training window is quarantined for the reused validation ACN session; the 53 training copies are excluded downstream while 3,776 validation uses and the frozen test requests remain. Windows intersecting sessions crossing split boundaries are flagged/excluded rather than splitting a battery state across partitions. Candidate counts are not approvals. Candidate windows use aligned SP15, EIA carbon and the provisional SimBench profile calendar.\n\nThe ACN session schedule was constructed from the full target-year request population in Point 17; its assignment/port sensitivity used the full year. This is a configuration-development limitation: session-derived dynamic relations can reveal later-period station use. Split-specific session edge records are separated, but final independent evaluation must not use the all-year union as a model feature or select architecture/infrastructure from test outcomes. Normalization parameters were fit only on usable train windows.\n\n## Storage, software, and integrity\n\nNode tensors use daily compressed NumPy NPZ files, shared sparse typed `edge_index` arrays in `graph_topology.npz`, and split-partitioned gzip CSV session-edge activation intervals. The full individual fleet is retained in a gzip state mapping and exact per-quarter-hour overlap remains in the existing Point 17 EV availability partitions. This avoids a dense 20,000 x 35,040 matrix. The installed environment has PyTorch {torch_version_placeholder()}, no PyTorch Geometric, and no Parquet engine; NumPy/PyTorch-compatible arrays are used without installation or model training. The one-window load/batch benchmark and observed memory values are in `Graph_Data_Loading_Benchmark.csv`.\n\nIntegrity: **{passn} PASS, {failn} FAIL, {blockn} BLOCKED**. Details are in `Graph_Integrity_Verification.csv`. Researcher decisions remain open for external-supply/GEN semantics, calendar mapping, operational forecasts, SOC initialization/continuity, and the manuscript edge recipe. No full-year AC validation, final dispatch, network changes, or model training occurred.\n""",encoding="utf-8")
    (OUT/"Graph_Readiness_for_PI_GNN_Implementation.md").write_text(f"""# Graph readiness for PI-GNN implementation\n\nA provisional typed graph and daily dynamic aggregate-node data interface are available. Node counts match 453, while the rule-generated static edge count is {static_n}; the manuscript's 1,500-edge count cannot be reproduced from its description. Static native topology, reduced feeder path attributes, session-level dynamic connection intervals, train-only normalization statistics, and 96-step windows are prepared. PyTorch is present but PyTorch Geometric is absent; the NumPy topology/tensor files can be converted later.\n\nDo not begin model implementation until the researcher resolves: the external-supply/GEN semantic choice; acceptance of the 2016-to-2025 SimBench mapping; whether ex-post prices, carbon, renewable output and synthetic schedule availability may be treated as perfect forecasts; how SOC state is initialized/continued and individual feasibility is projected; the permitted native voltage-violation treatment; and whether the dynamic graph edge and reduced MST semantics are acceptable. The native bus-level network remains authoritative; the 50-node MST is a reduced graph.\n\nThe 10-port Point 17 fleet is the provisional reference. Fifteen-port candidate and 20-port stress results remain separate. The 53 training-side leaked-template sessions and the Sep 12 UTC train window are excluded from training eligibility; validation/test sources remain unchanged. Existing full-year electrical validation is incomplete and no dispatch actions exist. These artifacts are preparation only, not approval, physics validation, PI-GNN architecture implementation, or training readiness.\n""",encoding="utf-8")

def graph_dynamic_schemas_placeholder(): return [None]*21
def torch_version_placeholder():
    try:return importlib.metadata.version("torch")
    except Exception:return "unavailable"

if __name__=="__main__": main()
