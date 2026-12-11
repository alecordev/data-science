# Time, Schedules and Planning

*Chapter 6 of Thinking It Through*

Time is the one resource that everyone has in the same quantity and that cannot be saved up. Reasoning about it well means being able to calculate with clocks and calendars, to plan tasks that depend on each other, to judge how long things will really take, and to fit commitments into a limited week. This chapter covers the arithmetic of time (durations, time zones, dates), the logic of scheduling (what must happen before what, and what can happen at once), and the habits that make plans realistic.

## The arithmetic of clocks and calendars

### Adding and subtracting times

Time does not work in tens. An hour has 60 minutes and a day 24 hours, so you have to **carry** at 60 and 24.

*Example 1.* A film starts at 7:45 pm and lasts 2 hours 35 minutes. When does it end?

Add the hours: 7:45 pm plus 2 hours is 9:45 pm. Add 35 minutes: 9:45 plus 35 is 9:80, which carries to 10:20 pm. The film ends at 10:20 pm.

*Check:* 7:45 to 10:00 is 2 hours 15 minutes. From 10:00 to 10:20 is 20 more minutes. 2:15 plus 0:20 is 2:35. Correct.

*Example 2.* How long from 9:50 am to 1:15 pm?

Count up in steps: 9:50 to 10:00 is 10 minutes. 10:00 to 1:00 pm is 3 hours. 1:00 to 1:15 is 15 minutes. Total: 3 hours 25 minutes.

### 12-hour and 24-hour clocks

In 24-hour time, 15:30 is 3:30 pm. To convert, subtract 12 from afternoon hours: 18:45 is 6:45 pm. Midnight is 00:00 and noon is 12:00. Be careful with "12 am" and "12 pm", which people misread. Writing "noon" and "midnight", or using the 24-hour clock, avoids this. Midnight is also ambiguous for dates: "midnight on Friday" could mean the start or the end of Friday. Say "11:59 pm Friday" or "00:00 Saturday" when it matters.

### Decimal hours

Time in hours and minutes is often converted to decimal hours for payroll and rates. 1 hour 30 minutes is 1.5 hours. 2 hours 20 minutes is 2 plus 20/60, which is 2.33 hours, not 2.20. 45 minutes is 0.75 hours. To convert decimals back, multiply the decimal part by 60: 3.4 hours is 3 hours plus 0.4 times 60, which is 24 minutes, so 3 hours 24 minutes.

*Example 3.* An employee is paid 18 euros an hour and works 7 hours 40 minutes. Pay? 40 minutes is 0.667 hours, so 7.667 hours. 7.667 times 18 is 138 euros.

### Days, weeks and months

- A week is 7 days. 100 days is 14 weeks and 2 days.
- Months have 28 to 31 days. "Thirty days hath September, April, June and November"; all the rest have thirty-one, except February, which has 28 (29 in a leap year).
- A leap year occurs every 4 years, except century years not divisible by 400. So 2024 was a leap year, 1900 was not, and 2000 was.
- To find the day of the week for a date some days ahead, use remainders after dividing by 7. If today is Wednesday, what day is it 100 days from now? 100 divided by 7 is 14 remainder 2. Two days after Wednesday is Friday.

*Example 4.* A rental starts on 28 January and lasts 45 days. When does it end (counting the start day as day 1)?

January has 31 days. From 28 January, days left in January including the 28th: 4 (28, 29, 30, 31). Remaining: 45 minus 4, which is 41. February (in a non-leap year) has 28 days: 41 minus 28 is 13. So the last day is 13 March. If counting the start as day 0 (the rental ends 45 days after the start), it is 14 March. **Whether you count the first day changes the answer by one.** State your convention, or use "until" and "inclusive" explicitly. This "fence-post" issue also appears in other places: a fence with 10 sections needs 11 posts.

### Time zones

The Earth turns 360 degrees in 24 hours, 15 degrees per hour, and the world is divided into time zones, mostly one hour apart (with some half-hour and 45-minute exceptions). Zones are written as offsets from UTC (Coordinated Universal Time), such as UTC plus 1 or UTC minus 5. Many places change their offset for daylight saving time, at different dates in different countries, so check.

*Example 5.* A meeting is at 14:00 in London (UTC+0 in winter). What time is it in New York (UTC-5 in winter) and Tokyo (UTC+9)?

New York is 5 hours behind: 09:00. Tokyo is 9 hours ahead: 23:00 on the same day.

*Example 6.* A flight leaves London at 11:30 and lands in New York at 14:10 local time (UTC-5; London is UTC+0). How long is the flight?

Convert both to UTC. 11:30 UTC departure. Arrival: 14:10 local is 14:10 plus 5 hours, which is 19:10 UTC. Duration: 19:10 minus 11:30, which is 7 hours 40 minutes.

The rule: **convert to a common time (UTC) before subtracting.**

For scheduling across zones, find the overlap of working hours. London 9:00 to 17:00 and New York 9:00 to 17:00 overlap only from 14:00 to 17:00 London time (9:00 to 12:00 New York), a window of 3 hours. Add Tokyo and there may be no shared hour at all. Share times in several zones, or in UTC, to prevent mistakes.

## Rates of work and elapsed time

If a task takes T hours alone, its rate is 1/T of the job per hour. Rates add when people work together (as with the pipes in Chapter 4).

*Example 7.* Ana can paint a fence in 6 hours, and Ben in 3 hours. Together? Rates 1/6 plus 1/3 is 1/6 plus 2/6, which is 3/6, which is 1/2 per hour. They finish in 2 hours (if they do not get in each other's way).

*Example 8.* A report takes 3 people 8 hours. How long for 4 people? Person-hours: 24. With 4 people: 6 hours. This assumes the work divides cleanly, which many tasks do not. A famous remark by the software engineer Fred Brooks, "adding manpower to a late software project makes it later", points out that new people need time to be brought up to speed and communication overhead grows. Nine women cannot make a baby in one month.

## Dependencies: what must happen before what

Many projects are collections of tasks with **dependencies**: task B cannot start until task A has finished. Mapping the dependencies shows the shortest possible time to finish, and which tasks cannot slip without delaying everything.

### The critical path

Suppose you are preparing a dinner party. The tasks and times:

| Task | Time | Must come after |
|---|---|---|
| A. Shop for ingredients | 60 min | none |
| B. Prepare the sauce | 30 min | A |
| C. Cook the sauce | 45 min | B |
| D. Prepare the dessert | 40 min | A |
| E. Chill the dessert | 120 min | D |
| F. Set the table | 15 min | none |
| G. Serve | 0 min | C, E, F |

Draw each path from start to finish and add the durations:

- Path A, B, C, G: 60 plus 30 plus 45, which is 135 minutes.
- Path A, D, E, G: 60 plus 40 plus 120, which is 220 minutes.
- Path F, G: 15 minutes.

The longest path, A, D, E, G, is 220 minutes, which is 3 hours 40 minutes. This is the **critical path**: it sets the minimum total time. Delaying any task on the critical path delays dinner. The other paths have **slack**: the sauce path has 220 minus 135, which is 85 minutes of slack, and the table-setting has 205 minutes of slack. If you want to speed up dinner, you must shorten the critical path (say, buy a ready-made dessert, saving 160 minutes of D and E), and then the sauce path (135 minutes) becomes critical.

Real insights follow from this:

- **Do long, waiting tasks first.** Start the dessert (which needs 2 hours of chilling) early, because it is on the critical path.
- **Fill idle time with parallel tasks.** While the dessert chills, make the sauce.
- **Do not waste effort speeding up tasks with slack.** Hurrying to set the table does not help.

### Working backwards from a deadline

If dinner must be served at 19:30, the critical path of 220 minutes means you must begin shopping by 15:50 (19:30 minus 3 hours 40 minutes). Add a buffer: aim to start at 15:30.

### Parallel versus sequential work

Tasks that depend on each other must be done in series. Tasks that are independent can be done in parallel by different people (or by one person while waiting for something, such as laundry running or a cake baking). Total elapsed time is often much less than the sum of the work if you arrange parallel tasks well. But a single person cannot do two active tasks at once: parallel only works when there is waiting time or more than one worker.

## Scheduling a day or week

### Time budgeting

A week has 168 hours. Typical allocation: sleep 7 to 8 hours a night, or 49 to 56 hours. Work 40 hours plus commute perhaps 5 to 10. Meals, personal care, chores about 20 to 30. That leaves perhaps 30 to 40 hours of discretionary time, less than most people imagine. A useful exercise is to write down where your 168 hours go.

*Example 9.* You want to study 6 hours a week, exercise 3 hours a week, and cook 5 dinners (1 hour each). Your free evenings are 4 evenings of 3 hours (12 hours) plus 8 hours of weekend. Total available: 20 hours. Wanted: 6 plus 3 plus 5, which is 14 hours. That leaves 6 hours of margin, enough, if scheduled well, but not much if the week has surprises. Notice what the arithmetic tells you: the plan is feasible, but only with discipline.

### Fixed first, flexible second

Place fixed commitments (work, appointments, school pick-ups) first. Then schedule the important flexible tasks, then smaller ones. Leave gaps. A schedule packed to 100 percent has no room for the unexpected, and unexpected things always happen.

### Travel time and transitions

A common error is counting the meeting but not getting to it. A meeting at 14:00 that is 25 minutes away requires leaving at 13:35 at the latest, and 13:25 with a buffer. Moving between tasks also takes mental time. Back-to-back meetings without breaks leave no time to prepare or to rest.

### The planning fallacy and the 90-90 rule

People systematically underestimate how long tasks will take (see Chapter 3). A joking rule from software engineering says that "the first 90 percent of the code takes the first 90 percent of the time, and the remaining 10 percent takes the other 90 percent". It captures a real pattern: the last stages (testing, polishing, handing over) take longer than planned. Hofstadter's Law makes the same point with some humour: "It always takes longer than you expect, even when you take into account Hofstadter's Law."

Remedies:

1. **Use reference classes.** If similar tasks took 2 to 4 days before, expect 2 to 4 days, not 1.
2. **Break tasks into small pieces** that you can estimate, and include the hidden ones: reviewing, fixing, waiting for others.
3. **Add buffers** to the total and not to every task. A buffer added to every task gets used up (as expected by Parkinson's law: work expands to fill the time available).
4. **Estimate in ranges** and track actuals to improve.
5. **Plan for interruptions.** If you are interrupted often, assume only 5 or 6 productive hours in an 8-hour day.

## Recurring events and cycles

### Periods and frequencies

If an event happens every 4 days and another every 6 days, they coincide every 12 days (the **least common multiple**). If both happen today, they coincide again in 12 days. Bus A runs every 15 minutes and Bus B every 20 minutes. If both leave at 8:00, they next leave together at 9:00 (LCM of 15 and 20 is 60).

*Example 10.* You take a medicine every 8 hours starting at 6:00. The times are 6:00, 14:00 and 22:00. A medicine "three times a day" is not necessarily the same as every 8 hours (which would include a dose in the night). Follow the instruction given.

### Rotas and shifts

A rota of 4 people covering 7 days has 28 person-days a week, 7 per person. A worker on a "4 on, 3 off" pattern works 4 of every 7 days, about 57 percent. To cover a service 24 hours a day with 8-hour shifts, you need 3 shifts a day, so 21 shifts a week, and each person working 5 shifts a week supports 21 divided by 5, so at least 5 people, in practice 6 or more to allow for leave and sickness.

## Deadlines and lead times

### Lead time

Anything with a delivery, processing or approval period has a lead time. If a visa takes 4 to 6 weeks, an application should go in at least 8 weeks before travel to allow for the upper bound and a margin. If a package takes 3 to 5 working days to arrive, order 7 days before you need it.

### Working days

"10 working days" excludes weekends and public holidays. From a Monday, 10 working days later is the Monday two weeks later (if there are no holidays), since 5 working days a week gives 2 weeks. The date is 14 calendar days later. One holiday adds a day.

### Slack and safety margins

A rule from engineers: **the more uncertain the duration, the larger the margin.** Always give yourself a margin proportional to the cost of being late. For a flight, arriving 2 hours early is normal because missing it is costly. For a casual coffee, 5 minutes will do.

## A worked planning problem

*You are organising a small workshop for 20 people on Saturday of next week, starting at 10:00. Today is Monday of this week. Tasks: book the room (the venue needs 3 working days to confirm), send invitations (needs the room confirmed first; allow 5 working days for replies), order lunch (the caterer needs 2 working days' notice and the headcount from the replies), print handouts (the print shop needs 1 working day), prepare slides (4 hours of work). Is there enough time, and what is the critical path?*

Work out the dates.

1. **Book the room:** do it Monday. Confirmed after 3 working days: Thursday this week.
2. **Send invitations** on Thursday, as soon as the room is confirmed.
3. **Replies:** 5 working days after Thursday is Thursday next week (Friday, Monday, Tuesday, Wednesday, Thursday).
4. **Order lunch:** the caterer needs 2 working days' notice for a Saturday event, so the order must be placed by Thursday next week (Thursday and Friday are the two working days). The headcount arrives on Thursday, exactly when it is needed.
5. **Handouts and slides** are not on the critical path. Slides need 4 hours of work and the printing 1 working day, so they can be done any time before Thursday next week.

The critical path is room, invitations, replies, lunch order: Monday to Thursday of next week. It fits, but with **zero slack**: if the venue takes a day longer, or replies come in late, the lunch order is late. The calculation does not say "all is well". It says "this works only if nothing slips". To build in slack, you could do one or more of these: send the invitations at once with the venue marked "to be confirmed", shorten the reply deadline to 3 days, order lunch for an estimated 20 with an adjustment allowed later, or choose a venue that confirms the same day.

This kind of reasoning, finding the binding constraint and then deciding what to change, is the main value of working through the dependencies.

## Time management without the myths

- **Prioritise by importance and urgency.** A well-known grid (often attributed to Dwight Eisenhower) sorts tasks into urgent and important, important but not urgent, urgent but not important, and neither. Most of the value is in the second group (planning, health, learning, relationships), which is easy to neglect because it never feels urgent.
- **Batch similar tasks.** Switching between tasks costs time and focus.
- **Protect focused time.** Block periods for deep work, and silence notifications.
- **Do the hardest thing when your energy is highest.** For many people that is the morning, though not all.
- **Use lists, but keep them short.** A daily list of three important things is more useful than a list of thirty.
- **Say no to or defer low-value commitments.**
- **Rest is not wasted time.** Sleep and breaks improve the quality of the rest of the day.

## Common mistakes

- **Counting only the work and not the waiting.**
- **Forgetting travel, setup and cleanup time.**
- **Fence-post errors:** counting both ends or neither.
- **Mixing time zones or ignoring daylight saving changes.**
- **Averaging optimistic estimates** with no buffer.
- **Assuming that adding people always speeds things up.**
- **Planning for an ideal day** with no interruptions.
- **Treating the schedule as fixed** when new information arrives. Replan.

## A short problem set

1. A bus leaves at 8:47 and the journey takes 1 hour 28 minutes. When does it arrive?
2. A meeting is 15:00 in Berlin (UTC+1). What time is it in Los Angeles (UTC-8)?
3. A project has tasks: A (3 days), B (2 days, after A), C (4 days, after A), D (1 day, after B and C). What is the minimum duration and what is the critical path?
4. Two machines: one fills a batch in 12 minutes, another in 8 minutes. If both work together on one big batch, how long?
5. You start work at 9:00 and finish at 17:30 with a 45-minute unpaid lunch. How many hours do you work?
6. A task is estimated at 5 days in the best case, 8 in the most likely, and 17 in the worst case. A common formula (PERT) uses (best plus 4 times most likely plus worst) divided by 6. What is the estimate?

### Answers

1. 8:47 plus 1:28 is 10:15.
2. Berlin 15:00 is UTC 14:00. Los Angeles is UTC-8, so 06:00.
3. Paths: A, B, D is 3 plus 2 plus 1, which is 6 days. A, C, D is 3 plus 4 plus 1, which is 8 days. Minimum duration is 8 days. The critical path is A, C, D. B has 2 days of slack.
4. Rates: 1/12 plus 1/8 is 2/24 plus 3/24, which is 5/24 of a batch per minute. Time: 24/5, which is 4.8 minutes.
5. From 9:00 to 17:30 is 8.5 hours. Minus 0.75 hours is 7.75 hours, which is 7 hours 45 minutes.
6. (5 plus 4 times 8 plus 17) divided by 6 is (5 plus 32 plus 17) divided by 6, which is 54 divided by 6, which is 9 days. Note that the estimate is higher than the most likely value (8) because the worst case is further from it than the best.

## Key ideas

- Carry at 60 and 24 when adding times; convert to decimals carefully; convert time zones through UTC.
- Mind the fence-post problem: count the first day or not, and state the convention.
- Map dependencies. The critical path sets the minimum time; tasks off it have slack.
- Start long, waiting-heavy tasks early and use waiting time for other tasks.
- Estimate with history and ranges, put buffers on the whole plan, and expect to replan.

## Practice

1. Draw the dependencies for a project you are working on and find the critical path.
2. For one week, track where your time goes, and compare with your plan.
3. Pick a meeting across time zones and write the time in each participant's local time.
