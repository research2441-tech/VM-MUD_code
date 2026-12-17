"""Data preparation for the revised VM-MUD study.

Run once before the experiment scripts. Set CS_WORKDIR to the work folder (default: current folder);
raw files go to $CS_WORKDIR/.cache/{data,iot23} and windowed features to $CS_WORKDIR/.cache/feat.
The sections below are the cells that produced the features used in the paper, in the order they were run."""
import os
os.environ.setdefault('CS_WORKDIR', '.')


# ======================================================================
# Download CIC-MalMem-2022 and BETH (public mirrors on Hugging Face)
# ======================================================================
import os, subprocess, time
cache=os.path.join(os.environ['CS_WORKDIR'],'.cache','data'); os.makedirs(cache,exist_ok=True)
base={'MalMem2022.csv':'https://huggingface.co/datasets/bvk/CIC-MalMem-2022/resolve/main/MalMem2022.csv'}
for s in ['training','validation','testing']:
    base[f'beth_{s}.csv']=f'https://huggingface.co/datasets/peytonjoyce/beth-dataset/resolve/main/labelled_{s}_data.csv'
for fn,u in base.items():
    p=os.path.join(cache,fn)
    if not os.path.exists(p) or os.path.getsize(p)<1000:
        t=time.time(); subprocess.run(['curl','-sSL','--retry','3','-o',p,u],check=True); print(fn, round(time.time()-t,1),'s')
    print(fn, os.path.getsize(p))

# ======================================================================
# Download the IoT-23 per-capture Parquet files used in the study
# ======================================================================
import os, subprocess, time, pyarrow.parquet as pq, pandas as pd, numpy as np
cache=os.path.join(os.environ['CS_WORKDIR'],'.cache','iot23')
base='https://huggingface.co/datasets/Lystea/IOT23-PARQUET/resolve/main/'
caps=['CTU-IoT-Malware-Capture-%s-1.parquet'%i for i in [1,3,7,8,9,20,21,34,35,36,42,44,48,49,52,60]]+['CTU-Honeypot-Capture-4-1.parquet','CTU-Honeypot-Capture-5-1.parquet','Somfy-01.parquet']
t=time.time()
for fn in caps:
    p=f'{cache}/{fn}'
    if not os.path.exists(p): subprocess.run(['curl','-sSL','--retry','3','-o',p,base+fn],check=True)


# ======================================================================
# Build 60-s IoT-23 windows per device (batched pass over all captures)
# ======================================================================
import os, time, gc, pyarrow.parquet as pq, pandas as pd, numpy as np, ipaddress
W=os.environ['CS_WORKDIR']; cache=f'{W}/.cache/iot23'; out=f'{W}/.cache/feat/iot23'; os.makedirs(out,exist_ok=True)
caps=sorted([f for f in os.listdir(cache) if f.endswith('.parquet')])
cols=['src_ip','dst_ip','ts_start','label_binary','l4_proto','src_port','dst_port','duration','packets','packets_rev','bytes','bytes_rev','tcp_flags','dns_present']
WIN=60.0
HOSTS={}
def isprivate(ip):
    try: return ipaddress.ip_address(ip).is_private
    except: return False
def ent_counts(c):
    p=c/c.sum(); return float(-(p*np.log2(p)).sum())
def feats(d,host,tmin):
    out_=(d.src_ip.values==host)
    peer=np.where(out_,d.dst_ip.values,d.src_ip.values); pport=np.where(out_,d.dst_port.values,d.src_port.values)
    bo=np.where(out_,d.bytes.values,d.bytes_rev.values); bi=np.where(out_,d.bytes_rev.values,d.bytes.values)
    po=np.where(out_,d.packets.values,d.packets_rev.values); pi=np.where(out_,d.packets_rev.values,d.packets.values)
    up=pd.unique(peer); privmap=dict(zip(up,[isprivate(x) for x in up]))
    x=pd.DataFrame({'w':((d.ts_start.values-tmin)//WIN).astype(np.int64),'ts':d.ts_start.values,'peer':peer,'pport':pport,
        'outb':out_.astype(np.int8),'mal':(d.label_binary.values=='malicious').astype(np.int8),
        'syn_only':((d.l4_proto.values==6)&(d.tcp_flags.values==2)).astype(np.int8),'noresp':(pi==0).astype(np.int8),
        'tcp':(d.l4_proto.values==6).astype(np.int8),'udp':(d.l4_proto.values==17).astype(np.int8),'icmp':(d.l4_proto.values==1).astype(np.int8),
        'wk':(pport<1024).astype(np.int8),'peer_priv':pd.Series(peer).map(privmap).values.astype(np.int8),
        'dns':d.dns_present.fillna(False).values.astype(np.int8),
        'lbo':np.log1p(np.clip(bo,0,None)),'lbi':np.log1p(np.clip(bi,0,None)),'ldur':np.log1p(np.clip(np.nan_to_num(d.duration.values),0,None)),
        'po':po,'pi':pi})
    g=x.groupby('w')
    f=g.agg(n_flows=('mal','size'),n_peers=('peer','nunique'),n_ports=('pport','nunique'),out_frac=('outb','mean'),syn_only=('syn_only','mean'),
            noresp=('noresp','mean'),tcp=('tcp','mean'),udp=('udp','mean'),icmp=('icmp','mean'),wk_port=('wk','mean'),peer_priv=('peer_priv','mean'),
            dns=('dns','mean'),lbo_mean=('lbo','mean'),lbo_std=('lbo','std'),lbi_mean=('lbi','mean'),lbi_std=('lbi','std'),
            ldur_mean=('ldur','mean'),ldur_std=('ldur','std'),po_mean=('po','mean'),pi_mean=('pi','mean'),mal_frac=('mal','mean'))
    f['peer_ent']=x.groupby(['w','peer']).size().groupby(level=0).agg(lambda c: ent_counts(c.values))
    f['port_ent']=x.groupby(['w','pport']).size().groupby(level=0).agg(lambda c: ent_counts(c.values))
    xs=x.sort_values(['w','ts']); xs['iat']=xs.groupby('w').ts.diff()
    f['iat_mean']=xs.groupby('w').iat.mean()
    return f
t0=time.time()
for fn in caps:
    name=fn.replace('.parquet',''); op=f'{out}/{name}.parquet'
    if os.path.exists(op): continue
    pf=pq.ParquetFile(f'{cache}/{fn}')
    # host: most frequent private src ip from first batch(es)
    first=next(pf.iter_batches(batch_size=500000,columns=['src_ip'])).to_pandas().src_ip.value_counts()
    host=next(ip for ip in first.index if isprivate(ip))
    tmin=pq.read_table(f'{cache}/{fn}',columns=['ts_start']).column(0).to_numpy().min()
    parts=[]; carry=None; unsorted=0
    for b in pf.iter_batches(batch_size=1500000,columns=cols):
        d=b.to_pandas(); d=d[(d.src_ip==host)|(d.dst_ip==host)]
        if carry is not None: d=pd.concat([carry,d],ignore_index=True)
        if len(d)==0: continue
        w=((d.ts_start.values-tmin)//WIN).astype(np.int64)
        unsorted+=int((np.diff(w)<0).sum())
        last=w.max(); keep=w<last
        parts.append(feats(d[keep],host,tmin)); carry=d[~keep]
        del d,b; gc.collect()
    if carry is not None and len(carry): parts.append(feats(carry,host,tmin))
    f=pd.concat(parts); f=f.groupby(level=0).first() if f.index.duplicated().any() else f
    dup=int(pd.concat(parts).index.duplicated().sum())
    full=pd.DataFrame(index=pd.RangeIndex(0,int(f.index.max())+1,name='w')); f=full.join(f)
    f['n_flows']=f.n_flows.fillna(0); f=f.fillna(0.0); f['label']=(f.mal_frac>0).astype(int)
    f['capture']=name; f['host']=host; f['t']=f.index*WIN; f=f.reset_index(); f.to_parquet(op)
    print(name,host,'windows',len(f),'nonempty',int((f.n_flows>0).sum()),'mal',int(f.label.sum()),'unsorted_steps',unsorted,'split_windows',dup,round(time.time()-t0),'s',flush=True)
    del parts,f; gc.collect()

# ======================================================================
# Recompute the eight large captures exactly after sorting by time
# ======================================================================
import os, time, gc, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, pandas as pd, numpy as np, ipaddress
W=os.environ['CS_WORKDIR']; cache=f'{W}/.cache/iot23'; out=f'{W}/.cache/feat/iot23'
cols=['src_ip','dst_ip','ts_start','label_binary','l4_proto','src_port','dst_port','duration','packets','packets_rev','bytes','bytes_rev','tcp_flags','dns_present']
WIN=60.0
def isprivate(ip):
    try: return ipaddress.ip_address(ip).is_private
    except: return False
def ent_counts(c):
    p=c/c.sum(); return float(-(p*np.log2(p)).sum())
def feats(d,host,tmin):
    out_=(d.src_ip.values==host)
    peer=np.where(out_,d.dst_ip.values,d.src_ip.values); pport=np.where(out_,d.dst_port.values,d.src_port.values)
    bo=np.where(out_,d.bytes.values,d.bytes_rev.values); bi=np.where(out_,d.bytes_rev.values,d.bytes.values)
    po=np.where(out_,d.packets.values,d.packets_rev.values); pi=np.where(out_,d.packets_rev.values,d.packets.values)
    up=pd.unique(peer); privmap=dict(zip(up,[isprivate(x) for x in up]))
    x=pd.DataFrame({'w':((d.ts_start.values-tmin)//WIN).astype(np.int64),'ts':d.ts_start.values,'peer':peer,'pport':pport,
        'outb':out_.astype(np.int8),'mal':(d.label_binary.values=='malicious').astype(np.int8),
        'syn_only':((d.l4_proto.values==6)&(d.tcp_flags.values==2)).astype(np.int8),'noresp':(pi==0).astype(np.int8),
        'tcp':(d.l4_proto.values==6).astype(np.int8),'udp':(d.l4_proto.values==17).astype(np.int8),'icmp':(d.l4_proto.values==1).astype(np.int8),
        'wk':(pport<1024).astype(np.int8),'peer_priv':pd.Series(peer).map(privmap).values.astype(np.int8),
        'dns':d.dns_present.fillna(False).values.astype(np.int8),
        'lbo':np.log1p(np.clip(bo,0,None)),'lbi':np.log1p(np.clip(bi,0,None)),'ldur':np.log1p(np.clip(np.nan_to_num(d.duration.values),0,None)),
        'po':po,'pi':pi})
    g=x.groupby('w')
    f=g.agg(n_flows=('mal','size'),n_peers=('peer','nunique'),n_ports=('pport','nunique'),out_frac=('outb','mean'),syn_only=('syn_only','mean'),
            noresp=('noresp','mean'),tcp=('tcp','mean'),udp=('udp','mean'),icmp=('icmp','mean'),wk_port=('wk','mean'),peer_priv=('peer_priv','mean'),
            dns=('dns','mean'),lbo_mean=('lbo','mean'),lbo_std=('lbo','std'),lbi_mean=('lbi','mean'),lbi_std=('lbi','std'),
            ldur_mean=('ldur','mean'),ldur_std=('ldur','std'),po_mean=('po','mean'),pi_mean=('pi','mean'),mal_frac=('mal','mean'))
    f['peer_ent']=x.groupby(['w','peer']).size().groupby(level=0).agg(lambda c: ent_counts(c.values))
    f['port_ent']=x.groupby(['w','pport']).size().groupby(level=0).agg(lambda c: ent_counts(c.values))
    xs=x.sort_values(['w','ts']); xs['iat']=xs.groupby('w').ts.diff(); f['iat_mean']=xs.groupby('w').iat.mean()
    return f
redo=['CTU-IoT-Malware-Capture-%s-1'%i for i in [35,36,48,49,52,60,7,9]]
t0=time.time()
for name in redo:
    old=pd.read_parquet(f'{out}/{name}.parquet'); host=old.host.iloc[0]
    t=pq.read_table(f'{cache}/{name}.parquet',columns=cols)
    m=pc.or_(pc.equal(t['src_ip'],host),pc.equal(t['dst_ip'],host)); t=t.filter(m)
    tmin=pc.min(t['ts_start']).as_py()
    t=t.take(pc.sort_indices(t,[('ts_start','ascending')]))
    w=np.floor((t['ts_start'].to_numpy()-tmin)/WIN).astype(np.int64)
    bounds=np.searchsorted(w,np.arange(0,w.max()+2,60))  # chunks of 60 windows, never splitting a window
    parts=[]
    for a,b in zip(bounds[:-1],bounds[1:]):
        if b>a: parts.append(feats(t.slice(a,b-a).to_pandas(),host,tmin))
    del t; gc.collect()
    f=pd.concat(parts); assert not f.index.duplicated().any()
    full=pd.DataFrame(index=pd.RangeIndex(0,int(f.index.max())+1,name='w')); f=full.join(f)
    f['n_flows']=f.n_flows.fillna(0); f=f.fillna(0.0); f['label']=(f.mal_frac>0).astype(int)
    f['capture']=name; f['host']=host; f['t']=f.index*WIN; f=f.reset_index(); f.to_parquet(f'{out}/{name}.parquet')
    ch=(f.label.values!=old.label.values[:len(f)]).sum() if len(f)==len(old) else 'len-diff'
    print(name,'windows',len(f),'mal',int(f.label.sum()),'label changes vs batched',ch,'max |dn_flows|',float(np.abs(f.n_flows.values-old.n_flows.values[:len(f)]).max()) if len(f)==len(old) else '-',round(time.time()-t0),'s',flush=True)
    gc.collect()

# ======================================================================
# Build 1-s BETH kernel-event windows
# ======================================================================
import os, pandas as pd, numpy as np
W=os.environ['CS_WORKDIR']; cache=f'{W}/.cache/data'; out=f'{W}/.cache/feat'
use=['timestamp','processId','parentProcessId','mountNamespace','processName','hostName','eventId','eventName','stackAddresses','argsNum','returnValue','sus','evil']
parts=[]
for s in ['training','validation','testing']:
    d=pd.read_csv(f'{cache}/beth_{s}.csv',usecols=use); d['split']=s; d['hid']=s[:3]+':'+d.hostName; parts.append(d)
b=pd.concat(parts,ignore_index=True); del parts
G={'file':['close','openat','security_file_open','fstat','stat','access','lstat','getdents64','open','faccessat'],
   'delete':['unlink','unlinkat','security_inode_unlink'],'net':['connect','socket','getsockname','bind','accept4','accept','listen'],
   'proc':['clone','execve','security_bprm_check','sched_process_exit','kill','prctl'],'priv':['cap_capable','setuid','setgid','setregid','setreuid','setfsgid','setfsuid'],
   'perm':['fchmod','chmod','fchownat','lchown','mknod','symlink'],'fd':['dup','dup2','dup3'],'sys':['umount','mount','bpf','memfd_create']}
inv={e:g for g,es in G.items() for e in es}; b['grp']=b.eventName.map(inv).fillna('sys')
for g in G: b['g_'+g]=(b.grp==g).astype(np.int8)
b['fail']=(b.returnValue<0).astype(np.int8); b['p1']=(b.parentProcessId==1).astype(np.int8)
b['spawn']=b.eventName.isin(['clone','execve']).astype(np.int8); b['depth']=b.stackAddresses.str.count(',')+1
def ent(c): p=c/c.sum(); return float(-(p*np.log2(p)).sum())
for WIN in [1.0]:
    b['w']=(b.timestamp//WIN).astype(int)
    g=b.groupby(['hid','w'])
    f=g.agg(n_events=('eventId','size'),n_proc=('processId','nunique'),n_pname=('processName','nunique'),n_evtype=('eventId','nunique'),
        n_ns=('mountNamespace','nunique'),fail=('fail','mean'),p1=('p1','mean'),spawn=('spawn','sum'),args=('argsNum','mean'),depth=('depth','mean'),
        **{'g_'+k:('g_'+k,'mean') for k in G},evil=('evil','max'),evil_n=('evil','sum'),sus=('sus','max'),split=('split','first'))
    f['ev_ent']=b.groupby(['hid','w','eventId']).size().groupby(level=[0,1]).agg(lambda c: ent(c.values))
    f=f.reset_index(); f['n_events_log']=np.log1p(f.n_events); f['spawn_log']=np.log1p(f.spawn); f['t']=f.w*WIN
    f.to_parquet(f'{out}/beth_windows.parquet')
    print(WIN, f.shape); print(f.groupby('hid').agg(n=('w','size'),evil=('evil','sum'),sus=('sus','sum')).to_string())
t=b[b.hid=='tes:ip-10-100-1-217']; print('test host evil time range', t[t.evil==1].timestamp.min(), t[t.evil==1].timestamp.max(), 'events/s max', t.groupby(t.timestamp.astype(int)).size().max())