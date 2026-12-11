# Reading Tables, Charts and Data

*Chapter 9 of Thinking It Through*

Every day you meet numbers presented in tables and charts: bank statements, energy bills, sports tables, weather forecasts, product comparisons, news graphics. Some are clear and honest. Others are confusing, or arranged so as to persuade rather than inform. This chapter shows how to read data presentations carefully, how to answer questions from them, and how to build simple summaries yourself. It covers tables, the main chart types, common distortions, summary measures (mean, median, range and spread), percentages and rates, and a method for working through a data problem from start to finish.

## Start with the question

Before you look at the numbers, ask what you want to know. A table with 200 cells holds many answers. Decide what you are trying to find out:

- **A single value:** What was the cost in March?
- **A comparison:** Which region sold more?
- **A trend:** Is it rising?
- **A relationship:** Do sales rise when the temperature does?
- **A distribution:** How are values spread? Are there outliers?
- **A part-to-whole:** What share is spent on rent?

Your question tells you which numbers to read and which to ignore.

## Reading a table

A table has **rows**, **columns**, **headings** and **units**. Before reading any numbers:

1. **Read the title and the notes.** What is being measured, for what place, and for what period?
2. **Check the units.** Thousands of euros? Percent? Per person? Seasonally adjusted?
3. **Check the headings.** Which variable is in the rows and which in the columns?
4. **Look for totals and subtotals**, and check whether the parts add up.
5. **Look for footnotes**, which often hide definitions and exceptions.

### Example 1: A simple sales table

| Region | Q1 | Q2 | Q3 | Q4 | Year |
|---|---|---|---|---|---|
| North | 120 | 135 | 150 | 180 | 585 |
| South | 95 | 100 | 90 | 115 | 400 |
| East | 80 | 85 | 110 | 130 | 405 |
| West | 140 | 130 | 125 | 140 | 535 |
| **Total** | 435 | 450 | 475 | 565 | 1,925 |

(Units: thousand euros.)

Questions and answers.

- *Which region had the highest annual sales?* North, with 585 thousand euros.
- *Which quarter had the highest total?* Q4, at 565.
- *What share of the year's sales came from the South?* 400 divided by 1,925, which is about 0.208, so 20.8 percent.
- *Which region grew most from Q1 to Q4 in absolute terms?* North: 180 minus 120, which is 60. East grew by 50 and South by 20; West was flat (0).
- *In percentage terms?* North: 60/120, which is 50 percent. East: 50/80, which is 62.5 percent. South: 20/95, which is 21.1 percent. West: 0. East grew most in percentage terms. **Absolute and percentage change can rank things differently**, because percentage change is relative to a base.

Check the totals: North row adds 120 plus 135 plus 150 plus 180, which is 585. Column Q1: 120 plus 95 plus 80 plus 140, which is 435. Cross-check: the row totals add to 585 plus 400 plus 405 plus 535, which is 1,925, which matches the grand total. Cross-checking totals is a quick way to catch typos.

## Reading charts

Different charts serve different purposes.

### Line chart: change over time

Use for trends. Look at the direction, the steepness, any turning points, seasonal repeats, and sudden jumps. Check the axis scale and the time range.

### Bar chart: compare categories

Use to compare amounts across groups. The **length** of the bar encodes the value, so the axis should start at zero. If it does not, differences are exaggerated.

### Pie chart: parts of a whole

Use only for a few categories that sum to 100 percent. Humans are poor at comparing angles and areas. If there are more than about five slices, or if values are similar, use a bar chart. A pie of "share of the household budget" with five or fewer slices works. A pie with 12 slices is hard to read.

### Histogram: distribution of a single variable

Bars show how many observations fall in each range (bin). Look at the shape: symmetric, skewed (long tail to one side), several peaks (bimodal), gaps. The shape affects which summary you should use. For skewed data (incomes, house prices), the median is better than the mean.

### Scatter plot: relationship between two variables

Each point is one observation. Look for a pattern: rising (positive relationship), falling (negative), none, or curved. Look for **outliers** (points far from the rest) and clusters. A pattern does not prove cause. Chapter 12 covers this.

### Box plot

Summarises a distribution: the box spans the middle half of the data (from the first to the third quartile), the line inside is the median, whiskers extend to typical extremes, and dots show outliers. Useful for comparing groups side by side.

### Maps

Colour-shaded maps (choropleths) can mislead: large, sparsely populated regions dominate visually even though few people live there. Counts mapped without adjusting for population tend to show where people live. Rates (per 100,000 people) are fairer.

## How charts mislead (usually by accident)

### Truncated axes

A bar chart whose axis begins at 90 instead of 0 makes a rise from 92 to 96 look like a doubling. Check where the axis starts. Line charts may sensibly begin elsewhere, but note it.

### Stretched or squashed scales

The same data on a tall, narrow chart looks dramatic. On a wide, short chart it looks flat. Check the scale marks, and not only the shape.

### Dual axes

A chart with two different y-axes (left for one series, right for another) lets the designer make any two lines appear to move together or apart by choosing the scales. Treat dual-axis charts with scepticism.

### Cherry-picked time windows

A chart that starts at the bottom of a dip makes everything after it look like growth. Ask for a longer time range.

### Cumulative versus per-period

A cumulative total (running total) can only rise. A chart of "total cases to date" always goes up, even when the situation is improving. Look at the new amounts per period.

### Area and volume as size

A pictogram that doubles the height of an icon to show a doubling also quadruples the area (and, if 3D, multiplies the volume by 8), so the visual impression is far larger than the real change.

### Missing context

A number without a comparison, a baseline or a denominator does not tell you much. "Crime up 20 percent" from what base, and in which period? "Sales of 2 million" compared with what target?

### Outliers and aggregation

An average hides subgroups. A school with an average score of 70 may have two groups, one at 90 and one at 50. Ask how the data are distributed.

### Simpson's paradox

A trend visible in several groups can reverse when the groups are combined. A famous example is a study of admissions to the University of California, Berkeley, in 1973, where overall figures suggested that men were admitted at a higher rate than women, yet in most individual departments women were admitted at equal or higher rates. The explanation was that women applied more to departments with lower admission rates overall. The overall and the per-department figures answer different questions, and deciding which one matters depends on the question.

Here is a numerical illustration, adapted from a well-known study of two treatments for kidney stones. Success counts for Treatment A and Treatment B, split by stone size:

| | Small stones | Large stones | All patients |
|---|---|---|---|
| Treatment A | 81 of 87 (93 percent) | 192 of 263 (73 percent) | 273 of 350 (78 percent) |
| Treatment B | 234 of 270 (87 percent) | 55 of 80 (69 percent) | 289 of 350 (83 percent) |

Treatment A has the higher success rate for small stones and for large stones. Yet Treatment B has the higher rate overall. The reason is that Treatment A was used mostly on the harder, large-stone cases (263 of its 350 patients), which have lower success rates for any treatment, while Treatment B was used mostly on small stones. The totals mix together two groups with different difficulty. In this case, the comparison within each stone size is the fairer one, because stone size affects both which treatment was chosen and the outcome. Always look at the breakdown before trusting a total.

## Summarising data: averages and spread

### Mean, median and mode

- **Mean:** sum divided by count. Affected by extreme values.
- **Median:** the middle value when sorted (or the average of the two middle values). Not affected much by extremes.
- **Mode:** the most common value.

*Example 2.* Monthly rents in a building: 800, 820, 850, 850, 900, 2,400. Mean: sum is 6,620, divided by 6, which is 1,103.33. Median: sorted, the middle two are 850 and 850, so 850. Mode: 850. One luxury flat at 2,400 pulls the mean up. "Typical" rent is closer to 850. Report both, or the median.

### Range and quartiles

The **range** is the maximum minus the minimum: 2,400 minus 800, which is 1,600. It depends on two extreme values only. The **interquartile range** (IQR) is the spread of the middle half of the data and is robust to outliers.

### Standard deviation, in plain words

The **standard deviation** measures typical distance from the mean. A small value means values are bunched near the mean, and a large one means they are scattered. For roughly bell-shaped data, about two thirds of values lie within one standard deviation of the mean, and about 95 percent within two.

*Example 3.* Two classes have a mean test score of 70. In class A, scores range from 65 to 75 (standard deviation about 3). In class B, from 30 to 100 (standard deviation about 20). The same average hides very different situations. A teacher would treat the two classes differently.

### Percentiles

The 90th percentile is the value below which 90 percent of the data fall. If your baby is on the 75th percentile for weight, 75 percent of babies of the same age weigh less than yours. A percentile is a position, not a score: being at the 75th percentile is not "75 percent of the way to something".

### Weighted averages

If groups have different sizes, weight them. A student's course mark: coursework 40 percent (score 80) and exam 60 percent (score 65). Weighted mean: 0.4 times 80 plus 0.6 times 65, which is 32 plus 39, which is 71. The simple average of 80 and 65 (72.5) would be wrong because the two parts do not count equally.

*Example 4.* A shop sells 100 shirts at 20 euros and 300 at 12 euros. Average price per shirt: (100 times 20 plus 300 times 12) divided by 400, which is (2,000 plus 3,600) divided by 400, which is 14 euros, not (20 plus 12) divided by 2, which is 16.

### Moving averages

To smooth noisy data, average each point with its neighbours. Weekly figures with big daily swings become clearer with a 7-day moving average. Remember that a moving average lags behind the real turning point.

## Percentages and rates

- **Share of total:** part divided by whole.
- **Rate:** events per unit of population or time, such as 4.2 per 1,000 people per year. Rates let you compare groups of different sizes.
- **Percentage change:** (new minus old) divided by old.
- **Percentage-point change:** the difference between two percentages. A rise from 20 percent to 25 percent is 5 percentage points, or 25 percent in relative terms.
- **Index numbers:** values relative to a base (often 100). If a price index goes from 100 to 112, prices rose 12 percent.

### Per-capita comparisons

Country A has 10 times the number of cases of Country B. But if A has 50 times the population, its rate per person is lower. Compare rates, not raw counts, unless the question is about totals.

*Example 5.* City P has 240 accidents a year and 800,000 people; city Q has 90 accidents and 250,000 people. Rates per 100,000: P is 240 divided by 8, which is 30. Q is 90 divided by 2.5, which is 36. Q has the higher rate, even though P has more accidents.

## Working through a data problem: a method

1. **State the question.**
2. **Look at the data presentation:** title, units, source, time period, definitions.
3. **Check for obvious issues:** totals, missing values, odd outliers, units mix-ups.
4. **Decide the right measure:** counts, rates, percentages, averages, medians.
5. **Compute or read off what you need.**
6. **Compare** to a relevant benchmark: earlier period, other group, target.
7. **Sanity-check** with estimation.
8. **State the answer with its limits:** what the data show and what they do not show.

### Example 6: A utility bill

*Your electricity use over six months, in kWh: Jan 420, Feb 390, Mar 350, Apr 300, May 270, Jun 250. The price is 0.28 euros per kWh plus a fixed charge of 8 euros a month. What was the total cost, and the average monthly cost?*

Total kWh: 420 plus 390 plus 350 plus 300 plus 270 plus 250, which is 1,980 kWh. Energy cost: 1,980 times 0.28, which is 554.40 euros. Fixed charges: 6 times 8, which is 48. Total: 602.40 euros. Average per month: 100.40 euros.

Trend: use fell each month, from 420 to 250, a drop of 170 kWh, which is 40.5 percent (170/420). That fits the season as heating use falls. It would be wrong to conclude that you had become more efficient without comparing the same months in the previous year.

## Surveys and samples

When data come from a survey, ask:

- **How many people responded,** and how were they chosen?
- **What exactly was asked,** and in what order?
- **What is the margin of error?** For a random sample of n people, the margin for a proportion near 50 percent is roughly 1 divided by the square root of n (as a rough rule). With n = 1,000, that is about 3 percentage points. With n = 100, about 10 points. So a poll of 100 people showing 52 percent against 48 percent tells you almost nothing.
- **Who is missing?** A poll via an online app reaches only app users.

## A short problem set

1. In Example 1, what percentage of the annual total was sold in Q4?
2. Find the mean and median of 12, 15, 15, 18, 20, 95.
3. A town's population rose from 40,000 to 46,000. What is the percentage increase?
4. A class of 10 scored: 55, 60, 65, 65, 70, 70, 70, 75, 80, 90. What are the mean, median and mode?
5. Sales rose from 30 percent market share to 36 percent. Describe the change in percentage points and in percent.
6. A bar chart shows two bars, 98 and 100, but the axis starts at 96. How tall does the second bar look compared with the first?

### Answers

1. Q4 total 565 divided by 1,925, which is about 29.4 percent.
2. Sum: 12 plus 15 plus 15 plus 18 plus 20 plus 95 is 175; mean is 29.2. Median: the middle values are 15 and 18, so 16.5. The outlier 95 distorts the mean.
3. 6,000/40,000 is 15 percent.
4. Sum: 700, mean 70. Median: the 5th and 6th values are both 70, so 70. Mode: 70 (appears three times).
5. 6 percentage points; 6/30, which is 20 percent in relative terms.
6. Above the axis start, the first bar is 2 units tall and the second is 4 units tall: the second looks twice as tall, though it is only 2 percent larger.

## Key ideas

- Start from your question and read titles, units, notes and definitions before the numbers.
- Check that totals add up, and cross-check rows and columns.
- Choose the right chart: lines for trends, bars for comparisons (from zero), histograms for distributions, scatter plots for relationships.
- Watch for truncated axes, dual axes, cherry-picked windows, cumulative totals and missing context.
- Use the median for skewed data, report spread as well as the average, and use weights when groups differ in size.
- Compare rates, not raw counts, and state limits.

## Practice

1. Take a chart from a news story and list three questions it cannot answer.
2. Redraw a bar chart from the news with the axis starting at zero and note how the impression changes.
3. Collect a week of one measurement from your own life (steps, spending, commute time) and report the mean, median and range.
