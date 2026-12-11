# Units, Rates and Conversions

*Chapter 4 of Thinking It Through*

A number without a unit is almost meaningless. "The package weighs 5" could be 5 grams or 5 kilograms. "The trip takes 2" could be hours or days. Many costly mistakes in engineering, medicine and everyday life are unit mistakes. In 1999 NASA lost the Mars Climate Orbiter, at a cost of hundreds of millions of dollars, largely because one team supplied thrust data in pound-force seconds while another expected newton seconds. The arithmetic was fine. The units were not.

This chapter teaches you to carry units through every calculation, convert between them reliably, handle rates such as speed, price per kilogram and fuel use, and use units themselves to check your work. It is one of the most useful practical skills in this book, because it turns a lot of confusing problems into mechanical ones.

## Units are part of the number

Write every quantity with its unit: 12 km, 3.5 kg, 90 minutes, 4.20 euros per litre. Units can be multiplied and divided just like numbers.

- 60 km/h times 2 h is 120 km. (The hours cancel, leaving km.)
- 120 km divided by 1.5 h is 80 km/h.
- 4.20 euros/litre times 35 litres is 147 euros. (The litres cancel.)

If your answer comes out in the wrong unit, you have made an error. Suppose you want a time and your calculation gives km times km/h. That cannot be right: you need distance divided by speed. **Check the units first, before you check the numbers.** It is a free error detector.

## Common units and sizes

### Length

- 1 kilometre (km) is 1,000 metres (m). 1 m is 100 centimetres (cm), and 1 cm is 10 millimetres (mm).
- 1 inch is 2.54 cm exactly. 1 foot is 12 inches, about 30.5 cm. 1 yard is 3 feet, about 0.914 m. 1 mile is 1,760 yards, about 1.609 km.

### Mass

- 1 kilogram (kg) is 1,000 grams (g). 1 tonne is 1,000 kg.
- 1 pound (lb) is about 0.4536 kg, or 453.6 g. 1 ounce (oz) is about 28.35 g. 16 oz make 1 lb.

### Volume

- 1 litre (L) is 1,000 millilitres (mL). 1 mL equals 1 cubic centimetre (cm cubed). 1 cubic metre is 1,000 litres.
- 1 US gallon is about 3.785 litres. 1 imperial (UK) gallon is about 4.546 litres. These differ, which matters when comparing fuel economy.
- 1 US cup is about 237 mL. 1 tablespoon is about 15 mL, and 1 teaspoon is about 5 mL. (A UK tablespoon is also about 15 mL, but cup measures vary by country.)

### Temperature

- Celsius to Fahrenheit: F equals C times 9/5 plus 32. For 20 C: 20 times 1.8 is 36, plus 32 is 68 F.
- Fahrenheit to Celsius: C equals (F minus 32) times 5/9. For 98.6 F: 66.6 times 5/9 is 37 C.
- Quick mental estimate: double the Celsius value and add 30. For 20 C that gives 70 F, close to the true 68 F. Water freezes at 0 C (32 F) and boils at 100 C (212 F) at sea level. Body temperature is about 37 C (98.6 F).

### Time

- 1 hour is 60 minutes, which is 3,600 seconds. 1 day is 24 hours, which is 1,440 minutes, or 86,400 seconds. 1 week is 7 days, which is 168 hours. A year is 365 days (366 in leap years).

### Area and the square trap

Area units are squared. 1 m is 100 cm, but 1 square metre is 100 times 100, so 10,000 square centimetres. Likewise 1 square kilometre is 1,000,000 square metres, and 1 hectare is 10,000 square metres (so 100 hectares make 1 square kilometre). 1 acre is about 4,047 square metres, so a hectare is about 2.47 acres. Volume units are cubed: 1 cubic metre is 100 times 100 times 100, so 1,000,000 cubic centimetres, which is 1,000 litres.

People often forget to square or cube the conversion factor. A room that measures 4 m by 5 m has an area of 20 square metres, not 2,000 square centimetres (which would be 200,000 square centimetres: 400 cm times 500 cm).

### Metric prefixes

| Prefix | Symbol | Factor |
|---|---|---|
| kilo | k | 1,000 |
| mega | M | 1,000,000 |
| giga | G | 1,000,000,000 |
| milli | m | 1/1,000 |
| micro | µ | 1/1,000,000 |
| nano | n | 1/1,000,000,000 |

Note: a capital M is mega and a small m is milli. A "mb" and "Mb" are different. In computing, 1 byte is 8 bits, so a "Mb" (megabit) is one eighth of a "MB" (megabyte). Internet speeds are usually quoted in megabits per second, and file sizes in megabytes. A 200 Mbps connection downloads at best about 25 megabytes per second (200 divided by 8), which means a 500 MB file takes about 20 seconds in ideal conditions.

## The conversion-factor method

The most reliable way to convert units is to multiply by fractions equal to 1. Write the conversion as a fraction with the unit you want on top and the unit you have on the bottom, so that the unwanted unit cancels.

### Example 1: Hours to seconds

*Convert 2.5 hours to seconds.*

2.5 h times (60 min / 1 h) times (60 s / 1 min). The hours cancel with the first denominator, and the minutes cancel with the second. This gives 2.5 times 60 times 60 seconds, which is 9,000 seconds.

### Example 2: Speed

*Convert 90 km/h to metres per second.*

90 km/h times (1,000 m / 1 km) times (1 h / 3,600 s). Kilometres cancel, hours cancel. 90 times 1,000 divided by 3,600 is 90,000 divided by 3,600, which is 25 m/s.

A handy rule: to convert km/h to m/s, divide by 3.6. 36 km/h is 10 m/s. To convert m/s to km/h, multiply by 3.6.

*Check:* 25 m/s means 25 metres each second. In one hour, 25 times 3,600 is 90,000 metres, which is 90 km. Correct.

### Example 3: A chain of conversions

*A recipe calls for 2 cups of milk. How many millilitres is that, and how many litres?*

Using 1 cup of about 237 mL: 2 times 237 is 474 mL, about 0.47 litres. If a recipe from a different country uses a 250 mL metric cup, 2 cups is 500 mL. Always check which "cup" a recipe means.

### Example 4: Currency

*You have 350 US dollars and the exchange rate is 0.92 euros per dollar. How many euros?*

350 USD times 0.92 EUR/USD is 322 EUR. The dollars cancel. If you instead had the rate in dollars per euro (1.087 USD per EUR), you would divide: 350 divided by 1.087 is about 322. It is the same answer. When using an exchange rate, ask which way the rate is quoted, then use the units to decide whether to multiply or divide. Note that money-changers apply a margin, so the rate you receive will be worse than the rate on the news.

## Rates

A **rate** compares two quantities with different units: kilometres per hour, euros per kilogram, words per minute, litres per 100 km. A **unit rate** has 1 in the denominator. Most everyday maths with rates comes from one idea: **quantity equals rate times amount**.

- Distance equals speed times time.
- Cost equals price per unit times number of units.
- Work done equals rate times time.
- Amount of fuel equals consumption per km times distance.

Rearrange to find the unknown: time equals distance divided by speed. Rate equals quantity divided by amount.

### Example 5: A journey with a change of speed

*You drive 60 km at 90 km/h, then 40 km at 50 km/h. What is the total time and average speed?*

First part: 60 divided by 90 is 0.667 hours, which is 40 minutes. Second part: 40 divided by 50 is 0.8 hours, which is 48 minutes. Total: 88 minutes, which is 1.467 hours. Total distance: 100 km. Average speed: 100 divided by 1.467 is about 68.2 km/h.

Notice that the average of 90 and 50 is 70, but the true average speed is 68.2. The average speed is **total distance divided by total time**, not the average of the speeds. You spent more time at the slower speed, so it counts for more.

### Example 6: The famous round trip

*You drive to a town at 60 km/h and return at 40 km/h on the same road. What is your average speed for the round trip?*

Many people say 50. Let the one-way distance be 120 km (any distance works). Going: 120 divided by 60 is 2 hours. Returning: 120 divided by 40 is 3 hours. Total distance 240 km, total time 5 hours. Average speed: 240 divided by 5 is 48 km/h, not 50. The answer is the **harmonic mean** of the two speeds: 2 times 60 times 40 divided by (60 plus 40), which is 4,800 divided by 100, giving 48.

### Example 7: Price per unit

*A 750 g jar of sauce costs 3.30 euros, and a 500 g jar costs 2.40 euros. Which is the better value?*

Unit prices: 3.30 divided by 750 is 0.0044 euros per gram, or 4.40 euros per kg. 2.40 divided by 500 is 0.0048 per gram, or 4.80 euros per kg. The larger jar is cheaper per kilogram, by about 8 percent. (But if you will not use it all before it spoils, the smaller jar may waste less. Value depends on use.)

Supermarkets often show a unit price on the shelf label. Compare those, and check that both use the same unit (per 100 g versus per kg), which is a common source of confusion.

### Example 8: Fuel economy

Fuel economy can be stated as distance per volume (miles per gallon, MPG; km per litre) or volume per distance (litres per 100 km). These are **inverses**, so they behave differently.

*Convert 40 miles per US gallon to litres per 100 km.*

40 miles is 40 times 1.609, which is 64.4 km. 1 US gallon is 3.785 litres. So 64.4 km uses 3.785 litres. For 100 km: 3.785 times 100 divided by 64.4 is 5.88 litres per 100 km.

*Check:* the rule of thumb is that L/100 km equals 235 divided by MPG (US). 235 divided by 40 is 5.875. Correct. For imperial gallons, the constant is about 282.5.

Using litres per 100 km has a useful property: fuel use adds in proportion to distance, so it is easier to compare. A car that goes from 10 to 20 MPG saves more fuel per mile than one that goes from 30 to 40 MPG, though both gain 10 MPG. To see it, compare fuel for 1,000 miles: 100 gallons at 10 MPG, 50 gallons at 20 MPG (saving 50), 33.3 gallons at 30 MPG, 25 gallons at 40 MPG (saving 8.3). Improving the worst vehicles matters most.

### Example 9: Work rates

*One pipe fills a tank in 6 hours, and another fills it in 4 hours. Together, how long?*

Rates: the first fills 1/6 of the tank per hour, and the second 1/4. Together, 1/6 plus 1/4 is 2/12 plus 3/12, which is 5/12 of the tank per hour. Time equals 1 divided by (5/12), which is 12/5 hours, which is 2.4 hours, or 2 hours 24 minutes.

*Check:* the combined time must be shorter than the faster pipe alone (4 hours), and it is.

## Dimensional analysis: using units to find the formula

If you are unsure how to combine quantities, let the units guide you.

*You know power in watts (joules per second) and time in seconds. What do you multiply to get energy in joules?*

Power times time: (J/s) times s is J. So energy equals power times time. In a household, a 2,000 W heater (2 kW) running for 3 hours uses 2 times 3, which is 6 kilowatt-hours (kWh). At 0.25 euros per kWh, that costs 1.50 euros.

*A tap delivers 8 litres per minute. How much water in 5 minutes?* (L/min) times min is L. 8 times 5 is 40 litres.

If a formula gives the wrong units, it is wrong. Suppose you try "time equals distance times speed". The units are km times km/h, giving km squared per hour, which is not a time. So the formula must be distance divided by speed.

## Densities and concentrations

A **density** is mass per volume: water is 1 kg per litre (1 g/mL). Oil is about 0.9 g/mL, so it floats on water. Concentration is amount per volume, such as grams of salt per litre of water.

*A brine of 35 g of salt in 1 litre of water. How much salt in 250 mL?* 35 g/L times 0.25 L is 8.75 g.

*Percent by weight:* 5 percent salt solution means 5 g of salt per 100 g of solution (not per 100 g of water). If you want 500 g of 5 percent solution, you need 25 g of salt and 475 g of water.

## Scale and maps

A map scale of 1:50,000 means 1 cm on the map is 50,000 cm on the ground, which is 500 m. So 4 cm on the map is 2 km. To find the ground distance, multiply the map distance by the scale denominator, then convert units: 4 cm times 50,000 is 200,000 cm, which is 2,000 m, which is 2 km.

Areas scale with the square: if a model is built at 1:10 scale, its surface area is 1/100 of the real thing, and its volume (and so mass, for the same material) is 1/1,000. That is why a model plane that is one tenth as long as a real one weighs far less than one tenth.

## Precision and significant figures with units

Your answer should not be more precise than your inputs. If a road is "about 12 km" and a car uses "about 6 litres per 100 km", the fuel used is about 0.72 litres, and you should say "about 0.7 litres", not "0.7200 litres". Round at the end.

When converting, do not invent precision. 5 miles is about 8 km, not 8.04672 km, if your original "5 miles" was approximate.

## A handful of everyday conversions to keep in your head

- 1 kg is about 2.2 lb. A 70 kg person weighs about 154 lb.
- 1 litre is about 1.06 US quarts, or 0.26 US gallons.
- 1 inch is about 2.5 cm. 1 foot is about 30 cm. 1 mile is about 1.6 km. 5 km is about 3 miles.
- 1 metre is about 3.3 feet.
- 100 km/h is about 62 mph. 60 mph is about 97 km/h.
- 1 kWh is the energy of a 1,000 W appliance running for an hour.
- 1 US dollar is not fixed: always check the day's rate.

## Common mistakes

- **Dropping units** halfway through a calculation.
- **Squaring or cubing the length factor incorrectly.**
- **Mixing mb and MB, or kg and lb, or US and imperial gallons.**
- **Averaging rates incorrectly.** Average speed is total distance over total time.
- **Converting in the wrong direction.** Use the fraction method and make the unwanted unit cancel.
- **Mixing time units in a rate**, such as per minute and per hour.
- **Ignoring currency margins and dates** in exchange rates.

## A short problem set

1. Convert 72 km/h to m/s.
2. A 2.5 kW kettle runs for 4 minutes. How much energy (in kWh), and what does it cost at 0.30 euros per kWh?
3. A room is 3.5 m by 4.2 m. How many square metres? How many 30 cm by 30 cm tiles (area 0.09 square metres) would cover it, ignoring waste?
4. You cycle 18 km in 1 hour 15 minutes. What is your average speed?
5. A car uses 7.5 litres per 100 km. How much fuel for a 640 km trip, and what does it cost at 1.85 euros per litre?
6. A medicine is 250 mg per 5 mL. How many mL give a 400 mg dose?

### Answers

1. 72 divided by 3.6 is 20 m/s.
2. 4 minutes is 4/60 of an hour, which is 0.0667 h. 2.5 kW times 0.0667 h is 0.1667 kWh. At 0.30 euros per kWh, the cost is 0.05 euros (5 cents).
3. Area: 3.5 times 4.2 is 14.7 square metres. Tiles: 14.7 divided by 0.09 is 163.3, so 164 tiles. (In practice, add 5 to 10 percent for cuts and waste.)
4. 1 hour 15 minutes is 1.25 h. 18 divided by 1.25 is 14.4 km/h.
5. 7.5 litres per 100 km times 6.4 (since 640 km is 6.4 hundreds of km) is 48 litres. Cost: 48 times 1.85 is 88.80 euros.
6. The concentration is 250 mg per 5 mL, which is 50 mg per mL. For 400 mg: 400 divided by 50 is 8 mL. (This is an arithmetic example only. Always follow the dose instructions given by a doctor or pharmacist.)

## Key ideas

- Always write the unit, and carry it through the calculation. Units cancel like numbers.
- Convert by multiplying by fractions equal to 1, arranged so that the unwanted unit cancels.
- Area units are squared and volume units are cubed, so square or cube the conversion factor.
- Quantity equals rate times amount. Average speed is total distance over total time.
- Use units to find formulas and to catch mistakes. Know the metric prefixes.
- Do not claim more precision than your inputs allow.

## Practice

1. Take three recipes or product labels and convert their quantities into the units you use at home.
2. Work out the cost per hour of running three of your household appliances, using their power rating and your electricity price.
3. For a journey you make regularly, calculate the average speed, and compare it to the speed limit.
