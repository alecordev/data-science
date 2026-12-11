# How GPS Works

The Global Positioning System, or GPS, lets a small receiver work out where it is on Earth to within a few metres. It was built by the United States Department of Defense, with the first satellite launched in 1978 and full operation declared in 1995. GPS is one example of a broader category called Global Navigation Satellite Systems, or GNSS. Others include Russia's GLONASS, Europe's Galileo and China's BeiDou.

## The satellites

GPS has a constellation of at least 24 operational satellites orbiting at an altitude of about 20,200 kilometres, in six orbital planes. They circle the Earth twice a day. This arrangement ensures that, from almost any point on the surface with a clear view of the sky, at least four satellites are visible.

Each satellite carries extremely accurate atomic clocks and continuously broadcasts a radio signal containing its position and the precise time the signal was sent.

## Measuring distance with time

A GPS receiver does not send anything to the satellites. It listens. Because radio waves travel at the speed of light, about 300,000 kilometres per second, the time a signal takes to arrive tells the receiver how far away the satellite is. Distance equals the speed of light multiplied by the travel time. An error of a single microsecond would amount to about 300 metres, so timing must be very precise.

## Trilateration

Knowing the distance from one satellite places you somewhere on a sphere around it. Two satellites narrow the position to a circle where two spheres intersect. A third gives two points, and one of them is usually far out in space, so it can be discarded. This process is called **trilateration**, and it differs from triangulation, which uses angles.

## Why four satellites?

The receiver's own clock is a cheap quartz clock, not an atomic one, so its time is slightly wrong. This error is treated as an additional unknown. A receiver therefore needs signals from at least four satellites to solve for four quantities: latitude, longitude, altitude and the clock error. With more satellites, the result becomes more accurate.

## Relativity

GPS satellites are affected by Einstein's theories of relativity. Because they move fast, their clocks run slightly slower, by about 7 microseconds per day. Because they are higher in Earth's gravity, their clocks run faster, by about 45 microseconds per day. The net effect is about 38 microseconds per day, and without correction, position errors would grow by roughly ten kilometres daily. The satellite clocks are adjusted to compensate.

## Sources of error

- **Atmosphere.** The ionosphere and troposphere slow the signals slightly.
- **Multipath.** Signals bouncing off buildings arrive late.
- **Satellite geometry.** Satellites bunched together in the sky give less precise positions.

Techniques such as differential GPS, satellite-based augmentation, and combining several systems improve accuracy to centimetres for surveying. Phones also use Wi-Fi, mobile networks and motion sensors to help when satellite signals are weak, for example indoors.
