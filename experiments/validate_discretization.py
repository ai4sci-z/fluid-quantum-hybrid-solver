"""Classical spatial and temporal validation, separate from solver error."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized,spsolve
from common.problems import couette,couette_reference,cylinder,advection_diffusion
from common.physics_validation import couette_diagnostics,cylinder_fields


def couette_errors(n,dt):
    config=dict(interior_points=n,height=1.,viscosity=.1,wall_speed=1.,dt=dt)
    A,f,y=couette(config)
    solve=factorized(sparse.csc_matrix(A))
    u=np.zeros(n); steps=round(.2/dt)
    for _ in range(steps): u=solve(u+f)
    exact=couette_reference(y,steps*dt,config)
    return {"n":n,"dt":dt,"relative_error":float(np.linalg.norm(u-exact)/np.linalg.norm(exact)),
            **couette_diagnostics(config,u)}


def manufactured(n,dt):
    config=dict(nx=n,ny=n,length=1.,dt=dt,diffusivity=.01,velocity_scale=1.,
                blob_width=.12,center_x=.3,center_y=.4)
    A,_,x,y,_=advection_diffusion(config)
    solve=factorized(sparse.csc_matrix(A)); X,Y=np.meshgrid(x,y); k=2*np.pi
    u=np.sin(k*X)*np.cos(k*Y); v=-np.cos(k*X)*np.sin(k*Y)
    def truth(t): return 1+.2*np.exp(-t)*np.sin(k*X)*np.cos(k*Y)
    c=truth(0).ravel()
    steps=round(.1/dt)
    for step in range(1,steps+1):
        t=step*dt; f=truth(t)-1
        cx=.2*np.exp(-t)*k*np.cos(k*X)*np.cos(k*Y)
        cy=-.2*np.exp(-t)*k*np.sin(k*X)*np.sin(k*Y)
        source=-f+u*cx+v*cy+2*config["diffusivity"]*k*k*f
        c=solve(c+dt*source.ravel())
    reference=truth(steps*dt).ravel()
    # Normalize by the transported perturbation, not the large constant offset.
    error=float(np.linalg.norm(c-reference)/np.linalg.norm(reference-1))
    return {"n":n,"dt":dt,"perturbation_relative_error":error,
            "mass_error":float(abs(c.mean()-1))}


def transport(n,dt):
    config=dict(nx=n,ny=n,length=1.,dt=dt,diffusivity=.01,velocity_scale=1.,
                blob_width=.12,center_x=.3,center_y=.4)
    A,c,_,_,_=advection_diffusion(config)
    solve=factorized(sparse.csc_matrix(A))
    for _ in range(round(.2/dt)): c=solve(c)
    return c.reshape(n,n)


def main():
    output=ROOT/"验证结果"/"离散核验"
    output.mkdir(parents=True,exist_ok=False)
    data={"couette_space":[couette_errors(n,.00025) for n in [16,32,64]],
          "couette_time":[couette_errors(127,dt) for dt in [.02,.01,.005,.0025]],
          "cylinder":[],"transport_manufactured":[],"transport_space":[],"transport_time":[]}
    for nr,nt in [(6,12),(12,24),(24,48)]:
        config=dict(radial_cells=nr,angular_cells=nt,radius=1.,outer_radius=4.,freestream_speed=1.)
        system,_,_,_=cylinder(config); phi=spsolve(sparse.csc_matrix(system.A),system.b)
        fields,metrics=cylinder_fields(config,phi)
        data["cylinder"].append({"nr":nr,"nt":nt,**metrics})
        np.savez_compressed(output/f"cylinder_{nr}_{nt}.npz",**fields)
    for n in [8,16,32]:
        data["transport_manufactured"].append(manufactured(n,.005*(8/n)**2))
    fine=transport(48,.00125)
    for n in [12,24]:
        coarse=transport(n,.00125); ratio=48//n
        restricted=fine.reshape(n,ratio,n,ratio).mean(axis=(1,3))
        data["transport_space"].append({"n":n,"fine_n":48,
            "relative_error_vs_fine_cell_average":float(np.linalg.norm(coarse-restricted)/np.linalg.norm(restricted))})
    reference=transport(24,.000625)
    for dt in [.02,.01,.005,.0025]:
        c=transport(24,dt)
        data["transport_time"].append({"n":24,"dt":dt,
            "relative_error_vs_small_dt":float(np.linalg.norm(c-reference)/np.linalg.norm(reference))})
    for key,metric in [("couette_space","relative_error"),("couette_time","relative_error"),
                       ("cylinder","weighted_velocity_error"),
                       ("transport_manufactured","perturbation_relative_error"),
                       ("transport_space","relative_error_vs_fine_cell_average"),
                       ("transport_time","relative_error_vs_small_dt")]:
        errors=[row[metric] for row in data[key]]
        if not np.all(np.diff(errors)<0): raise AssertionError((key,errors))
    (output/"summary.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(data,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__": main()
