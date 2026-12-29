# Flow past a circular cylinder

Hold a cylinder still in a steady stream. Why does the fluid move alternately up and down behind it?

The [notebook](../notebooks/wake.ipynb) measures this motion at three points. The [Python solver](../python/cylinder_wake/solver.py) generates the flow.

## Ideal cylinder

Start with the [circular cylinder in the potential-flow notes](https://github.com/abhiyanpaudel/potential-flow/blob/main/notes/potential_flow.md#circular-cylinder). Superpose a uniform stream of speed $U$ and a doublet of strength $2\pi U R^2$, with zero circulation. Measure the angle counterclockwise from the downstream axis.

$$
\psi_0=U(r-R^2/r)\sin\theta,\qquad
u_\theta(R)=-2U\sin\theta,\qquad C_p=1-4\sin^2\theta. \tag{1}
$$

The circle is a streamline. Fluid slips along it and front and rear pressures balance. The [source-panel notes](https://github.com/abhiyanpaudel/panel-methods/blob/main/notes/source_panel_method.pdf) give the pressure relation on p. 5, Eq. (18), and the cylinder example on pp. 17–18.

The calculation uses the [potential-flow Python function](https://github.com/abhiyanpaudel/potential-flow/blob/6d0f1160e0f8fadeeb3bc76754732983a92ea411/python/potential_flow/flow.py) when installed. A standalone run evaluates Eq. (1) directly.

## The wall

Scale lengths by the diameter $D=2R$ and velocities by $U$. The dimensionless cylinder radius is $1/2$. Time is $t^*=tU/D$ and $Re=UD/\nu$. Positive vorticity denotes counterclockwise local rotation. The positive clockwise circulation convention in the potential-flow notes is a separate sign choice.

Define $s=\log(2r)$ and $\omega=\partial_x v-\partial_y u$. Then

$$
u_r=\frac{\psi_\theta}{r},\qquad
u_\theta=-\frac{\psi_s}{r},\qquad
\psi_{ss}+\psi_{\theta\theta}=-r^2\omega. \tag{2}
$$

A stationary no-slip wall requires $\psi=\psi_s=0$ at $s=0$. There $\psi_{\theta\theta}=0$ as well. Expand the first two interior values about the wall. The combination $8\psi_1-\psi_2$ cancels the cubic term and leaves $2(\Delta s)^2\psi_{ss}$ to leading order.

$$
\omega_0=\frac{\psi_2-8\psi_1}{2r_0^2(\Delta s)^2}+O((\Delta s)^2). \tag{3}
$$

~~~python
w[0] = (psi[2]-8*psi[1])/(2*(r[0]*ds)**2)
~~~

Opposing tangential velocity gradients generate opposite signs of vorticity. Separation allows the two shear layers to enter the wake.

## Transport

For two-dimensional incompressible flow of a Newtonian fluid with constant kinematic viscosity, taking the curl of the momentum equation gives

$$
\frac{\partial\omega}{\partial t^*} =
\frac{1}{r^2}\left[\psi_s\omega_\theta-\psi_\theta\omega_s+
\frac{\omega_{ss}+\omega_{\theta\theta}}{Re}\right]. \tag{4}
$$

~~~python
adv = qs*(wp-wm)/(2*da) - qa*(w[2:]-w[:-2])/(2*ds)
lap = (wp-2*a+wm)/da**2 + (w[2:]-2*a+w[:-2])/ds**2
return (adv + lap/re)/r[1:-1]**2
~~~

Here qs and qa are derivatives of the streamfunction with respect to log radius and angle. The grid spans $0\leq s\leq4$, so the outer radius is $e^4/2$ diameters. The outer streamfunction is fixed to Eq. (1) and the outer vorticity to zero. These approximate far-field conditions and increasing physical cell width limit downstream accuracy.

The code solves for the correction $\psi-\psi_0$ with zero values at both radii. A sine transform in $s$ and Fourier transform in periodic $\theta$ diagonalize the centred second-difference operator. For radial mode $i$ and angular mode $j$ the divisor is

$$
\lambda_{ij}=\frac{4\sin^2(\pi i/(2N_s))}{\Delta s^2}
+\frac{4\sin^2(\pi j/N_\theta)}{\Delta\theta^2}. \tag{5}
$$

The first step uses forward Euler. Subsequent steps use second-order Adams–Bashforth with centred spatial differences. The time step is explicit. Reduce it when refining the grid or increasing viscosity.

A single initial vorticity perturbation $0.1\exp[-8((x-1)^2+y^2)]$ breaks reflection symmetry. No oscillation is prescribed. At Re = 26 the disturbance decays. At Re = 100 and 140 the wake develops alternating shedding. Startup and this seed affect the transient. The comparison uses later times.

## What the probe measures

At $\theta=0$ the cross-stream velocity is $v=u_\theta$. A centred radial difference and linear interpolation in radius give $v/U$ at $x/D=2,3,5$ on the centreline. The CSV headings v2/U, v3/U and v5/U refer to those stations.

Use one upward crossing of zero per full cycle. Interpolate linearly between samples. For $N$ complete periods,

$$
St=\frac{fD}{U}=\frac{N}{t^*_{N+1}-t^*_1}. \tag{6}
$$

~~~python
i = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
return t[i] - v[i]*(t[i+1]-t[i])/(v[i+1]-v[i])
~~~

[measure.py](../python/cylinder_wake/measure.py) reports no value for fewer than three complete cycles, peak-to-peak velocity below 0.01, or period variation above 5% of the mean (population standard deviation). These screening choices apply to this exercise. They do not define a physical transition Reynolds number.

## Checks

Use the final 40% of each record. $N_s$ counts radial intervals and $N_\theta$ counts angular samples. The last column uses the probe three diameters downstream.

| Run | Grid | Time step | Sample interval | Window | Cycles used | $St$ |
|---|---|---|---|---|---|---|
| [26](../data/26.csv) | 128 × 192 | 0.0005 | 0.06 | 36–60 | — | unresolved |
| [100 coarse](../data/coarse.csv) | 128 × 192 | 0.0025 | 0.10 | 72–120 | 7 | 0.16355 |
| [100](../data/100.csv) | 192 × 288 | 0.0012 | 0.06 | 72–120 | 6 | 0.16407 |
| [140](../data/140.csv) | 192 × 288 | 0.0012 | 0.06 | 72–120 | 8 | 0.18124 |

At Re = 100, Chan et al. [5] give 0.164 in their single-cylinder simulation and 0.163 in their experiment. The refined result agrees with the simulation to three decimal places. Moving the probe from two to five diameters gives 0.16407 at both ends to five decimal places. The waveform shifts in time as the wake travels downstream.

Grid spacing and time step changed together. This sensitivity check does not establish a convergence order, validate wall forces or resolve three-dimensional turbulence. Eq. (1) cannot recover pressure in this unsteady viscous wake.

## Playback

[export.py](../python/export.py) samples the last 24 time units at intervals of 0.12 on a Cartesian display grid spaced at $D/24$. Signed vorticity is clipped to ±4 and velocity components to ±2 before eight-bit encoding. Display particles move through these interpolated fields. The measurements use the original polar solution before clipping and quantization.

## References

1. J. D. Anderson Jr., *Fundamentals of Aerodynamics*, 6th ed., McGraw-Hill Education, 2017, §§3.13 and 3.18, Figs. 3.43–3.48, pp. 294–298. The real-cylinder comparison and choices Re = 26 and 140 follow Figs. 3.47 and 3.48. The water visualization on p. 298 shows streaklines. The fields here were computed independently.
2. P. K. Kundu, I. M. Cohen and D. R. Dowling, [*Fluid Mechanics*](https://shop.elsevier.com/books/fluid-mechanics/kundu/978-0-12-405935-1), 6th ed., §10.8, pp. 502–505, Figs. 10.18–10.21. Cylinder wakes, shedding frequency and the atmospheric example.
3. J. Katz and A. Plotkin, [*Low-Speed Aerodynamics*](https://doi.org/10.1017/CBO9780511810329.005), 2nd ed., §3.11, Eqs. (3.93)–(3.100). The circular cylinder in potential flow.
4. J. R. Chasnov, [*Flow Around a Cylinder*](https://www.math.hkust.edu.hk/~machas/flow-around-a-cylinder.pdf), HKUST, 2022, §§5–8, 12, 17–20. Background on log-polar coordinates, boundary conditions and streamfunction–vorticity methods. The perturbation, time integration, transform implementation and measurement choices are specified above.
5. A. S. Chan, P. A. Dewey, A. Jameson, C. Liang and A. J. Smits, [“Vortex suppression and drag reduction in the wake of counter-rotating cylinders”](https://doi.org/10.1017/jfm.2011.134), *Journal of Fluid Mechanics*, 2011, Table 2, p. 376. Only the single stationary cylinder benchmark is used.
6. M. Drela, [*Flight Vehicle Aerodynamics*](https://mitpress.mit.edu/9780262526449/flight-vehicle-aerodynamics/), MIT Press, 2014, Eq. (2.84), p. 40, and §4.12, pp. 87–88. For the airfoil approach see [“XFOIL: An Analysis and Design System for Low Reynolds Number Airfoils”](https://doi.org/10.1007/978-3-642-84010-4_1), 1989. XFOIL couples potential flow to integral boundary layers. The cylinder model here advances the two-dimensional vorticity equation in the domain.
7. A. Paudel, [Potential Flow, Circular cylinder](https://github.com/abhiyanpaudel/potential-flow/blob/6d0f1160e0f8fadeeb3bc76754732983a92ea411/notes/potential_flow.md#circular-cylinder) and [Source Panel Method](https://github.com/abhiyanpaudel/panel-methods/blob/651e80efef82b8f50965a262c67a062b7a9eadce/notes/source_panel_method.pdf), p. 5, Eq. (18), pp. 17–18. Sources for the ideal-flow comparison. The viscous solver is a new Python implementation. All four data files were generated with it.
