# Estimation and Fermi Problems

*Chapter 3 of Thinking It Through*

Some questions have no number to look up and no tidy data. How many piano tuners are there in a big city? How much water does your household use in a year? How long would it take to read all the books in a library? You can still reach a useful answer, usually within a factor of two or three, using only things you know and some careful reasoning. That is the art of **estimation**, and a particular style of it is named after the physicist Enrico Fermi, who was famous for such back-of-the-envelope calculations. In the story most often told, Fermi estimated the strength of the first atomic bomb test in 1945 by dropping scraps of paper and watching how far the blast wave carried them. The numbers in such stories vary in the telling, but the style, reasoning from simple known facts to a rough but meaningful answer, is real and extremely useful.

## Why estimate?

- **To decide quickly.** "Is this project 10 hours or 100?" matters more than "Is it 37 or 41?"
- **To check detailed work.** A rough figure tells you whether a precise calculation is plausible.
- **To find what matters.** The process reveals which quantities drive the answer.
- **To think under uncertainty.** Most important real-world numbers are not known exactly.
- **To plan.** Budgets, schedules and capacities start as estimates.

The goal is to be **roughly right**, not precisely wrong. A good estimate is accurate to within an order of magnitude (a factor of ten), and better is within a factor of two or three.

## The method

1. **State the question clearly,** with units and scope. ("Per year, in this city, for the whole population?")
2. **Break it into pieces** that you can estimate from knowledge or reasoning. Build a formula, such as: number of people times uses per person times amount per use.
3. **Estimate each piece,** using round numbers. Anchor to something you know.
4. **Combine the pieces.** Multiply and divide. Keep track of the units.
5. **Sanity check.** Compare with any known value, and consider the range. Is the answer plausible?
6. **Note the biggest uncertainties.** Which inputs, if wrong, would change the answer most?

It is vital to **keep numbers round** and to write them as powers of ten when they are very large or small. 3 million is 3 times 10 to the 6. A year is about 3 times 10 to the 7 seconds (3.15 times 10 to the 7, more exactly). A day is about 86,400 seconds, close to 10 to the 5.

## Useful anchors to remember

You can estimate far more if you carry a small set of reference numbers.

- **People:** world population about 8 billion; a large country such as the United States about 330 million; the United Kingdom about 67 million; a big city 5 to 10 million; a school class 25 to 30.
- **Time:** a year is about 365 days, 8,760 hours, or about 3.15 times 10 to the 7 seconds. A working year is about 2,000 hours (40 hours times 50 weeks). A human lifetime is about 80 years, or about 700,000 hours.
- **Sizes and speeds:** a person is about 1.7 m tall, and walks about 5 km/h. A car on a motorway travels about 100 to 120 km/h. A passenger jet cruises around 900 km/h. The Earth's circumference is about 40,000 km. The distance from London to New York is about 5,600 km.
- **Mass and volume:** a litre of water weighs 1 kg. A person weighs about 70 kg. A car weighs about 1,500 kg. An adult drinks about 2 litres of fluid a day. A bathtub holds about 150 to 200 litres.
- **Energy and money:** a person eats about 2,000 to 2,500 kilocalories a day. A household uses about 3,000 to 4,000 kilowatt-hours of electricity a year in many countries (it varies widely). A typical full-time salary in a rich country is perhaps 30,000 to 60,000 in local currency per year.
- **Rates of everyday activity:** a person reads about 200 to 250 words per minute; types about 40 words per minute; blinks about 15 times a minute; breathes about 12 to 20 times a minute at rest. A heart beats about 60 to 80 times a minute at rest.
- **Printing and text:** a typical book is about 80,000 to 100,000 words. A page has about 300 to 500 words.

These need not be exact. The important thing is to know them to within a factor of two.

## Worked example 1: Seconds in a lifetime

*How many seconds are in a typical human lifetime?*

A lifetime is about 80 years. A year is about 3 times 10 to the 7 seconds. So 80 times 3 times 10 to the 7 is 240 times 10 to the 7, which is 2.4 times 10 to the 9. About 2.5 billion seconds.

*Check:* 80 years times 365 days is 29,200 days. Times 86,400 seconds per day is about 2.5 billion (29,200 times 86,400 is 2,522,880,000). It agrees.

*Interpretation:* a billion seconds is about 32 years, so a lifetime is about 2.5 billion seconds, a number that is easier to feel than "a lot".

## Worked example 2: Water used by a household in a year

*Estimate the annual water use of a household of four.*

Break it into uses per person per day.

- Showers: about 1 per person per day, each about 7 minutes at about 10 litres a minute, so about 70 litres.
- Toilet: about 5 flushes per day at about 6 litres, so about 30 litres.
- Drinking, cooking and washing up: about 20 litres.
- Laundry and cleaning: about 20 litres per person on average.

That gives about 140 litres per person per day. Real figures reported for many European countries are around 120 to 150 litres per person per day, so this fits.

For a household of four: 140 times 4 is 560 litres a day. Times 365 days is about 204,000 litres, or about 200 cubic metres (1 cubic metre is 1,000 litres). A bathtub of 150 litres would be filled over 1,300 times.

*Sensitivity:* the shower is the largest single use. If showers are 5 minutes at 8 litres a minute (40 litres), the total drops to about 110 litres per person per day and the annual use to about 160 cubic metres. The answer is robust to within about 30 percent, which is good enough for most purposes.

## Worked example 3: Piano tuners

This is the classic Fermi problem: *how many piano tuners are there in a city of 3 million people?*

- Population: 3 million.
- Households: about 2.5 people per household gives about 1.2 million households.
- Fraction of households with a piano: perhaps 1 in 20 (5 percent). So about 60,000 pianos. (Add some for schools and venues: say 70,000.)
- Tuning: a piano is tuned about once a year.
- Time per tuning: about 2 hours, plus travel, so about 3 hours per piano.
- So total work: 70,000 times 3 hours is 210,000 hours per year.
- A tuner works about 1,800 hours a year, and perhaps two thirds of that is actual tuning and travelling, say 1,200 hours.
- Number of tuners: 210,000 divided by 1,200 is about 175.

So an estimate of about 150 to 200 piano tuners. Perhaps the real number is 100 or 300, and it would not matter: this shows that the answer is in the hundreds, not the tens or the thousands. The value of the exercise is the **structure**: population, to households, to pianos, to workload, to workers. Each step can be improved with real data.

## Worked example 4: Time to read a library

*A small library has 20,000 books. How long to read them all?*

- A book has about 80,000 words.
- Reading speed: 250 words per minute, so 80,000 divided by 250 is 320 minutes, about 5.3 hours per book.
- Total: 20,000 times 5.3 hours is about 106,000 hours.
- Reading 4 hours a day: 106,000 divided by 4 is 26,500 days, which is about 73 years.

So you could not read the whole library in one lifetime at 4 hours a day. This shows how the order of magnitude, not the exact figure, answers the question.

## Worked example 5: Is it worth driving to a cheaper shop?

*A shop 15 km away sells a TV for 40 euros less. Is the trip worth it?*

- Distance: 15 km each way, so 30 km round trip.
- Fuel and wear: a rough cost for running a car is about 0.15 to 0.30 euros per km in many places (fuel plus wear). At 0.20 euros, 30 km costs 6 euros.
- Time: about 20 minutes each way, so about 40 minutes plus shopping, say 1 hour. If you value your time at 15 euros an hour, that is 15 euros.
- Total cost of the trip: about 21 euros.
- Saving: 40 euros.
- Net gain: about 19 euros, for an hour. Marginal. If delivery is free or the price is similar online, there is no point. If the item is heavier or you need to return it, the extra cost rises.

This is an estimation with **personal values** (the value of time). The method shows that the decision depends on how you value your hour.

## Worked example 6: How many words in this book?

*Estimate the number of words in a 300-page paperback.*

- A page has about 300 words (a typical paperback).
- 300 pages times 300 words is 90,000 words.

Reasoning from the other direction: a typical novel takes about 6 to 8 hours to read at 250 words per minute, so 6 hours is 360 minutes times 250, which is 90,000. The two routes agree.

## Bounding: lower and upper limits

When you cannot estimate a quantity directly, **bound** it. Find a number that it must exceed and one that it must be below. Then take the geometric mean (the square root of the product) as your best guess.

*How many people are in the central train station at 8 am on a weekday?*

- Lower bound: surely more than 100.
- Upper bound: surely fewer than 100,000.
- Geometric mean: the square root of 100 times 100,000, which is the square root of 10,000,000, about 3,200.

A reasoned estimate (number of platforms times trains per hour times passengers per train) might refine this. But the bounds already say "thousands", not "hundreds" or "hundreds of thousands".

The **geometric mean** is better than the ordinary mean for guessing across orders of magnitude, because it sits in the middle in the sense of ratios. The average of 100 and 100,000 would be about 50,000, far too close to the upper limit.

## Handling uncertainty: ranges and error propagation

When you multiply several estimates, errors combine. If each of four inputs might be off by a factor of 2 in either direction, the product could be off by a factor of up to 16 in the worst case, though the errors tend to partly cancel. In practice, an estimate built from four or five pieces, each good to a factor of 2, is often good to within a factor of 3. A helpful discipline:

- Write each input as a **low, middle and high** value.
- Compute the result with all-low, all-middle and all-high values to get a range.
- See which input contributes most to the spread. Spend your effort improving that one.

*Example.* Delivery drivers per day: low 40, middle 60, high 90. Parcels per driver: low 80, middle 120, high 150. Total parcels: low 3,200, middle 7,200, high 13,500. The central value is 7,200 and the range is about 3,000 to 14,000. If more precision is needed, find out the real number of drivers or the real parcels per driver.

## Estimating costs and project time

Estimation is not only for puzzles. People estimate software projects, home renovations and trips every day, and are often too optimistic. Researchers describe a **planning fallacy**, identified by Daniel Kahneman and Amos Tversky, in which people underestimate how long tasks will take even when they know similar tasks have run over. Practical remedies:

- **Use history.** How long did similar tasks take last time? Use that, not your hopes.
- **Break the task into parts,** estimate each, and add them up. Remember the parts you forgot (testing, meetings, rework, delays).
- **Add a buffer** in proportion to the uncertainty, perhaps 25 to 50 percent for tasks with many unknowns.
- **Give a range.** "Between two and four weeks, most likely three."
- **Re-estimate as you learn.** After the first part is done, you know more.

## Estimating when you know little

Sometimes you do not know the anchor numbers. Strategies:

1. **Relate to something you know.** If you do not know the population of a country, compare its size with one you do know.
2. **Use your own life as a sample.** How many emails do you get a day? Multiply by the number of colleagues.
3. **Split into easier parts.** "How many cars are in the city?" becomes "How many households, and how many cars per household?"
4. **Use proportions.** The fraction of people who commute by car might be about a third. A third of 3 million is 1 million.
5. **Look up one number.** If one input dominates and you can check it, check it, then estimate the rest.

## Common mistakes

- **Needless precision.** Writing 0.3125 when your inputs are good to 30 percent.
- **Leaving out a step.** Forgetting that each person has two shoes, or that a year has 52 weeks and holidays.
- **Mixing units.** Hours and minutes, metres and kilometres.
- **Anchoring too hard.** The first number you think of sticks. Try to think of the range from both sides.
- **Overconfidence.** People who give a "90 percent range" are often right only about half the time. Widen your ranges.
- **Skipping the sanity check.** If the answer says every person in the country buys 30 cars a year, something is wrong.

## A short problem set

1. Estimate how many litres of coffee are drunk in a country of 60 million people in a year, if about half the population drinks coffee.
2. Estimate how many steps you walk in a year.
3. How long would it take to count to a million out loud?
4. Estimate the number of tennis balls that fit in a school bus.
5. Estimate how many text messages are sent per day in a city of 2 million.

### Sample answers (yours may reasonably differ)

1. 30 million coffee drinkers, about 2 cups a day, each about 0.2 litres, gives 0.4 litres per drinker per day, which is 12 million litres a day, and about 4.4 billion litres a year (12 million times 365). Real figures differ by country but are of this order.
2. About 7,000 steps a day on average, times 365, is about 2.5 million steps a year. At about 0.7 m a step, that is about 1,800 km a year.
3. Say each number takes about one second on average (shorter at the start and longer for big numbers, where saying "nine hundred and ninety-nine thousand nine hundred and ninety-nine" takes several seconds). That is 1 million seconds, about 11.6 days nonstop, and with longer numbers, closer to 20 days or more. Nobody could do it in a day.
4. A bus is about 12 m long, 2.5 m wide and 3 m high inside, roughly 90 cubic metres. A tennis ball has a diameter of about 6.7 cm, a volume of about 160 cubic centimetres, and balls packed randomly fill about 64 percent of the space. So 90 times 0.64 is about 58 cubic metres, which divided by 0.00016 is about 360,000 balls. Roughly a third of a million.
5. If an average person sends about 10 messages a day, and about 70 percent of 2 million people text, that is 1.4 million people times 10, so about 14 million messages a day. The true figure may be higher or lower, but it is in the tens of millions, not thousands.

## Key ideas

- Estimation means reaching a useful answer from round numbers and reasoning. Aim to be within a factor of two or three.
- Break questions into parts you can estimate, multiply, and check the result.
- Keep a small set of anchor numbers about people, time, size, energy and money.
- Bound a quantity between a lower and upper limit and take the geometric mean.
- Give ranges, find which input drives the spread, and improve it.
- Be wary of the planning fallacy: use history and add buffers.

## Practice

1. Pick a question about your own life (how much you spend on food in a year, how many hours you spend in meetings) and estimate it. Then check against real records.
2. Estimate something in your workplace that you could look up, then compare to see how close you were.
3. Write down five anchor numbers that you would find useful and check that they are right to within a factor of two.
