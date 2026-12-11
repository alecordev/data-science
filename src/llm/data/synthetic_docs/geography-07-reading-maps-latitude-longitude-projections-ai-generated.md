# Reading Maps: Latitude, Longitude and Projections

A map is a flat picture of a curved world. Understanding how locations are described and how maps distort the Earth helps us read them with care. The key tools are the coordinate system of latitude and longitude, and the choice of a map projection.

## Latitude and longitude

Every place on the Earth's surface can be described by two numbers.

**Latitude** measures how far north or south a place is from the equator, in degrees. The equator is 0 degrees, the North Pole is 90 degrees north and the South Pole is 90 degrees south. Lines of constant latitude are called **parallels**, and they are circles that run east to west, parallel to the equator. Notable parallels include the Tropic of Cancer at about 23.4 degrees north, the Tropic of Capricorn at about 23.4 degrees south, and the Arctic and Antarctic Circles at about 66.6 degrees north and south.

**Longitude** measures how far east or west a place is from the **prime meridian**, which passes through the Royal Observatory in Greenwich, London, and is defined as 0 degrees. Lines of constant longitude, called **meridians**, run from pole to pole. Longitude goes up to 180 degrees east and 180 degrees west, and the 180th meridian roughly follows the International Date Line.

So London lies at about 51.5 degrees north and 0 degrees longitude, while Sydney lies at about 33.9 degrees south and 151.2 degrees east. Coordinates are given as latitude first, then longitude. They may be written in degrees, minutes and seconds, or as decimal degrees, with negative numbers for south and west.

One degree of latitude is always about 111 kilometres, but a degree of longitude shrinks from about 111 kilometres at the equator to zero at the poles, since meridians converge.

## Finding longitude

Latitude can be found by measuring the angle of the Sun or the pole star above the horizon. Longitude was a notorious problem at sea, because it requires knowing the time difference between the ship's location and a reference point. In the eighteenth century, the English clockmaker John Harrison built marine chronometers accurate enough to solve the problem, after Parliament offered a large prize in 1714. The Earth turns 15 degrees every hour, so a ship whose noon is one hour earlier than Greenwich time is 15 degrees east of the prime meridian.

## Why projections distort

It is impossible to flatten a sphere without stretching, tearing or squeezing it. A **map projection** is a mathematical method of transferring the globe to a flat sheet. No projection can preserve everything. Cartographers usually choose which properties to maintain:

- **Shape** (conformal projections).
- **Area** (equal-area projections).
- **Distance** along certain lines.
- **Direction**.

## Common projections

**Mercator.** Created by Gerardus Mercator in 1569 for navigation. Lines of constant compass bearing appear as straight lines, which was valuable for sailors. It preserves local shapes and angles but badly exaggerates areas near the poles. Greenland looks as large as Africa, though Africa is about fourteen times larger. Web mapping services use a variant called Web Mercator.

**Gall–Peters.** An equal-area projection that shows the sizes of continents accurately, but distorts shapes. It was promoted in the 1970s as a fairer view of developing countries.

**Robinson and Winkel Tripel.** Compromise projections that balance distortions of area, shape and distance, and look pleasing. The Winkel Tripel has been used by National Geographic.

**Azimuthal projections.** Centred on a point, often a pole, so that distances from the centre are accurate. The United Nations emblem uses one centred on the North Pole.

**Conic projections.** Wrap a cone around the globe, and suit mid-latitude regions such as the United States.

## Other map features

- **Scale** tells how distance on the map relates to the real world. A scale of 1:50,000 means one centimetre on the map is 500 metres on the ground. A large-scale map shows a small area in detail, and a small-scale map shows a large area with less detail.
- **Contour lines** join points of equal elevation. Close lines indicate steep slopes.
- **A legend** explains the symbols.
- **Datums.** GPS uses a model of the Earth called WGS 84. Different datums can shift coordinates by metres.

When looking at any map, it is worth asking which projection it uses and what it is meant to show.
