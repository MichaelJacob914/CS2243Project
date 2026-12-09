"""Numerical regressions against the unchanged exact pilot and analytical identities."""
import csv
import numpy as np
import run as a


def main():
    def read(name):
        with (a.OUT / name).open() as f:
            return list(csv.DictReader(f))
    rows=read("curves.csv")
    nominal=[r for r in rows if (r['model'],r['K'],r['schedule'],r['clip'],r['actuator'],r['budget'],r['event']) ==
             ('route75','20','cosine','False','native','1.0','safe')]
    grid=a.pilot.Grid(20)
    errors=[abs(float(r['Q_integral'])-a.pilot.oracle(grid,int(r['k']),'native')[1]) for r in nominal]
    assert len(errors)==20 and max(errors)<.5/a.N
    gaussian=a.pilot.gaussian_control(grid)
    for model in ("gaussian","endpoint75"):
        tested=[r for r in rows if r['model']==model and r['actuator']=='native' and
                r['budget']=='1.0' and r['event']=='safe']
        assert len(tested)==20
        assert max(abs(r['Q']-float(s['Q_integral'])) for r,s in zip(gaussian,tested))<.5/a.N
    x=np.linspace(-4,4,81)
    for level in grid.a:
        assert max(abs(a.ppf(a.cdf(x,level,.75),level,.75)-x))<2e-7
    assert max(abs(a.suffix(x,grid.a,0,0.)-grid.prefix_e[-1]*x))<1e-13
    covariance=np.outer(np.diff(a.TENT),np.diff(a.TENT))+np.outer(np.diff(a.LAND),np.diff(a.LAND))
    a.write("increment_covariance.csv",[dict(i=i,j=j,cov_y=covariance[i,j],cov_x=0.,cov_xy=0.)
                                     for i in range(8) for j in range(8)])
    print(f"Exact pilot max absolute Q discrepancy: {max(errors):.8f}; integration bound: {.5/a.N:.8f}.")
    print(f"Physical clean increment covariance trace: {np.trace(covariance):.8f}.")


if __name__=="__main__":
    main()
