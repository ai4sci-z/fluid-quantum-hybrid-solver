"""Physical diagnostics independent of the quantum solver."""
import numpy as np


def couette_diagnostics(config, velocity):
    h = config["height"]/(len(velocity)+1)
    full = np.r_[0.,velocity,config["wall_speed"]]
    nu = config["viscosity"]
    return {"lower_wall_shear":float(nu*(-3*full[0]+4*full[1]-full[2])/(2*h)),
            "upper_wall_shear":float(nu*(3*full[-1]-4*full[-2]+full[-3])/(2*h)),
            "minimum_velocity":float(full.min()),"maximum_velocity":float(full.max())}


def cylinder_fields(config, phi):
    nr,nt=config["radial_cells"],config["angular_cells"]
    a,R,U=config["radius"],config["outer_radius"],config["freestream_speed"]
    h=(R-a)/nr; dtheta=2*np.pi/nt
    r=a+(np.arange(nr)+.5)*h
    theta=(np.arange(nt)+.5)*dtheta
    p=np.reshape(phi,(nr,nt))
    # Ghost cell values impose the same inner Neumann and outer Dirichlet data.
    outer=U*(R+a*a/R)*np.cos(theta)
    ghosts=np.vstack([p[0],p,2*outer-p[-1]])
    ur=(ghosts[2:]-ghosts[:-2])/(2*h)
    ut=(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1))/(2*dtheta*r[:,None])
    exact_ur=U*(1-a*a/r[:,None]**2)*np.cos(theta)
    exact_ut=-U*(1+a*a/r[:,None]**2)*np.sin(theta)
    wall_phi=(9*p[0]-p[1])/8
    wall_ut=(np.roll(wall_phi,-1)-np.roll(wall_phi,1))/(2*dtheta*a)
    cp=1-(wall_ut/U)**2
    cp_true=1-4*np.sin(theta)**2
    exact_phi=U*(r[:,None]+a*a/r[:,None])*np.cos(theta)
    weights=np.broadcast_to(r[:,None],p.shape)
    def weighted(err,truth):
        return float(np.sqrt(np.sum(weights*err**2)/np.sum(weights*truth**2)))
    velocity_error=float(np.sqrt(np.sum(weights*((ur-exact_ur)**2+(ut-exact_ut)**2))/
                                 np.sum(weights*(exact_ur**2+exact_ut**2))))
    metrics={"weighted_potential_error":weighted(p-exact_phi,exact_phi),
             "weighted_velocity_error":velocity_error,
             "surface_cp_rms_error":float(np.sqrt(np.mean((cp-cp_true)**2)))}
    return {"r":r,"theta":theta,"phi":p,"ur":ur,"ut":ut,"cp":cp,"cp_analytic":cp_true},metrics
