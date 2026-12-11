# Communicating Numbers, Statistics and Uncertainty

*Chapter 12 of The Craft of Clear Communication*

Numbers seem objective, but the way they are presented decides what people understand. The same data can be shown so that it clarifies or so that it misleads, often without any intention to deceive. A risk can sound alarming or trivial depending on whether it is stated in relative or absolute terms. A chart can suggest a dramatic change or a flat line depending on where its axis starts. A confident-sounding single figure can hide enormous uncertainty.

Anyone who reports results, whether a scientist, an analyst, a journalist, a manager or a curious person sharing an article, takes on a responsibility to help people form an accurate picture. This chapter covers the principles: choosing the right kind of number, making risks understandable, expressing uncertainty, describing evidence honestly, avoiding common statistical traps, designing honest charts, and reading headlines about research with care. It draws on the work of the psychologist Gerd Gigerenzer on risk literacy, David Spiegelhalter on communicating uncertainty, Hans Rosling on data and the world, and Edward Tufte on graphics.

## Start with the audience and the decision

Before choosing numbers, ask who will use them and for what. A board member deciding whether to fund a project needs the expected cost, the range and the main risk. A patient deciding whether to take a medicine needs the chance of benefit and of harm, in terms they can picture. A fellow researcher needs the full methods and the effect sizes. Overloading a general audience with every statistic buries the message, and giving specialists too little prevents them from checking your claims.

A good rule: **one main number, then the context it needs.** What is the figure, compared with what, how reliable is it, and what does it mean for the decision?

## Make numbers meaningful

A number on its own is hard to interpret. "The charity helped 2.4 million people." Is that a lot? Context gives meaning.

- **Compare.** To last year, to a benchmark, to a similar group, or to a familiar quantity. "That is about the population of Paris."
- **Scale to a human size.** "1 in 4 people" is easier to grasp than "25 percent", and "about 3 per classroom of 30" easier still.
- **Use consistent units and denominators.** Do not compare a rate per 1,000 with a rate per 100,000 in the same table.
- **Round sensibly.** "47.3862 percent" implies a precision that rarely exists. "About 47 percent" is easier to read and more honest.
- **Give the base.** Percentages without the number they are drawn from can be misleading: "100 percent increase" in a rare event might mean from 1 case to 2.
- **Avoid overwhelming strings of figures.** Use a table or chart, and highlight the key figure in the text.

### Orders of magnitude

Very large or small numbers are hard to feel. A million seconds is about 11.5 days. A billion seconds is about 32 years. Pairing such conversions with familiar anchors helps: "A million seconds is less than two weeks; a billion seconds is more than thirty years." The gap between a million and a billion is, to most people's intuition, much smaller than it really is.

## Risk: absolute, relative and natural frequencies

Risk communication is where presentation matters most, because decisions about health, safety and money depend on it.

### Relative risk versus absolute risk

Suppose a study finds that a drug reduces the risk of a certain event from 2 in 1,000 to 1 in 1,000. This can be described as:

- **Relative risk reduction:** "The drug halves your risk." (50 percent)
- **Absolute risk reduction:** "The drug lowers your risk from 0.2 percent to 0.1 percent, a drop of 0.1 percentage points." Or: "Out of 1,000 people taking the drug for the study period, one fewer has the event."

Both are true. The first sounds dramatic and the second modest. Gigerenzer and colleagues have shown repeatedly that reports which give only relative risks overstate benefits and harms in the minds of readers, doctors included. A fair report gives **both**, and, importantly, the absolute baseline. A related measure is the **number needed to treat (NNT)**: here, 1,000 people need to take the drug for one to benefit. NNT is intuitive for decisions, though also sensitive to time period.

The same applies to harms. "This food raises your risk of cancer by 18 percent" (a real type of headline, based on relative risk) tells you nothing until you know the baseline: if the lifetime risk is about 5 in 100, then an 18 percent relative increase is about 6 in 100: roughly one extra case in 100 people.

### Natural frequencies

When people are asked to reason about probabilities, such as the chance that a positive test result means they have a disease, they often go wrong if the information is given as percentages and conditional probabilities. Gigerenzer found that presenting the same information as **natural frequencies** (counts of people) greatly improves understanding.

Example. Suppose a disease affects 1 percent of people. A test detects 90 percent of those who have it (sensitivity) and wrongly flags 9 percent of those who do not (false-positive rate). If you test positive, what is the chance you have the disease?

In percentages, many people, including many doctors, answer around 90 percent. In natural frequencies:

> Imagine 1,000 people. About 10 have the disease; the test finds 9 of them. Of the 990 who do not have the disease, about 89 will test positive anyway. So about 98 people test positive, and only 9 of them have the disease. The chance that a positive result is a true positive is about 9 in 98, or roughly 9 percent.

This is the effect of **base rates**: when a condition is rare, most positive results come from the large group of healthy people, even with a good test. Neglecting the base rate is among the most common errors in probability reasoning (it is sometimes called the base rate fallacy). Using counts of people makes the logic visible.

### Time frames and reference classes

State the period and the group: "a 1 in 10,000 chance per flight" and "a 1 in 10,000 chance per year" are very different. Say who the numbers apply to: "for women over 50 who have never smoked". Averages for a population may not fit the individual in front of you.

### Risk comparisons: handle with care

Comparisons such as "the risk is about the same as driving 10 miles" can help, but only if the comparison risk is familiar and the framing is fair. Comparisons of voluntary and involuntary risks can feel dismissive. Where possible, let people see the numbers and decide.

### Positive and negative framing

"95 percent of patients survive" and "5 percent die" are equivalent, yet people respond differently. When the decision matters, present both frames, or a neutral count: "Out of 100 patients, 95 survive and 5 do not."

## Averages and spread

The **mean** (average) is sensitive to extreme values. The **median** (the middle value) is robust. A town in which nine people earn 30,000 and one earns 1,000,000 has a mean income of 127,000 and a median of 30,000. Neither alone describes it; reporting both, or the whole distribution, gives a fair view. Use the median for skewed data such as incomes, house prices and waiting times.

Always consider **spread**, how widely values vary. Two groups with the same mean can be very different: one tightly bunched, another widely scattered. Describe spread with a range, the interquartile range (the middle half of the values), or a standard deviation, and, for general audiences, with plain statements ("most people wait between 10 and 40 minutes").

Be wary of "the average person". The mean can be a value that nobody actually has. The classic example is that when the US Air Force measured thousands of pilots in the 1950s to design a cockpit for the "average" pilot, almost none of them were close to average on all dimensions, as the story is usually told. The lesson is that individual variation matters for design.

## Expressing uncertainty

All estimates from data come with uncertainty. Reporting a number without it invites false precision. There are several ways to express it, and the best depends on the audience.

### Ranges and intervals

- **Confidence interval:** a range computed from the data so that, if the procedure were repeated many times, a given percentage (often 95) of such intervals would contain the true value. It is commonly misinterpreted. It is not the range in which the true value lies with 95 percent probability, a claim that belongs to a different (Bayesian) kind of interval, though in practice many analysts use a loose reading. Telling a general reader "the true value is likely somewhere between 3 and 9 points" is a reasonable plain summary, as long as you do not claim more than it supports.
- **Margin of error:** common in polls. "Support is 52 percent, with a margin of error of plus or minus 3 points" signals that the real figure could be 49 to 55, and that a "lead" within the margin may not be a lead at all.
- **Prediction ranges:** forecasts should come with a range, not a single line. A forecast with a wide fan chart communicates that the future is uncertain.
- **Scenarios:** "best case, likely case, worst case" for decisions that need to be robust.

When you state a range, say what it represents (sampling error only? or all sources of uncertainty?). The margin of error in a poll covers sampling error but not the possibility that the sample is unrepresentative or that people answer untruthfully.

### Words versus numbers

Verbal expressions of probability are interpreted very differently. As noted in Chapter 1, early work by Sherman Kent found that "possible" and "probable" meant different things to different analysts. Later studies found similar variation among the general public. Words are easy and natural, but numbers are clearer. Where words are used, standard scales help. For example, the Intergovernmental Panel on Climate Change defines calibrated terms: "likely" means 66 to 100 percent probability, "very likely" means 90 to 100 percent, "about as likely as not" means 33 to 66 percent, and "unlikely" means 0 to 33 percent. When a field has a convention, state it. If not, add numbers in brackets: "likely (about 70 percent)".

### Confidence in the evidence versus the size of the uncertainty

Two different things can be uncertain. One is the *size* of an effect: it may lie between 3 and 9 points. The other is *our confidence in the whole analysis*: how good is the study, how consistent is the evidence, could there be a flaw? Some reports, such as those of the IPCC or the GRADE system in medicine, separate these, giving a rating of the quality of the evidence ("high", "moderate", "low") as well as the estimate and its range. For your own writing, say both: "We estimate a 6-point increase (range 3 to 9). The evidence is a single well-run trial, so we have moderate confidence."

### "Unknown unknowns"

Not all uncertainty can be quantified. The model may omit factors that matter. Good communication distinguishes **known risks** with measurable probabilities from **deep uncertainty** where we cannot even list the possibilities. In the second case, honesty means saying so: "We can't put a number on this."

### Be honest, not paralysing

Spiegelhalter and others have studied whether admitting uncertainty reduces trust. The research suggests that when uncertainty is communicated clearly and consistently, people's trust in the source tends to be affected only slightly (and in some studies the trust of those who prefer a clear message may drop a little), while credibility over time increases when forecasts are later shown to have been honest. A good approach is to say the best estimate first, then the range, then what would reduce the uncertainty. "Best estimate: 6 points. Plausible range: 3 to 9. Another six months of data would narrow it."

## Effect size and statistical significance

A common source of confusion is the difference between whether an effect is *real* and whether it is *large*.

- **Statistical significance** (often reported through a p-value) is about whether an observed difference would be surprising if there were no true effect. A p-value below 0.05 is a conventional threshold, but it is not the probability that the hypothesis is true, nor does it measure the size or importance of an effect.
- **Effect size** says how big the difference is. A very large study can detect a tiny, meaningless difference as "significant". A small study may fail to detect a large and important effect.

So report the **size of the effect, with its interval**, and give a sense of whether it matters in practice. "Significant" has an everyday meaning (important) that differs from its statistical meaning. In communication to general audiences, avoid the word unless you define it, and write "a clear difference" or "a small but measurable difference" instead.

The American Statistical Association issued a statement in 2016 cautioning against basing conclusions solely on whether a p-value passes a threshold. In writing, this means: do not divide results into "significant, therefore real" and "non-significant, therefore no effect". A non-significant result is often best described as *inconclusive*, particularly with small samples.

## Correlation, causation and what to say instead

"Correlation does not imply causation" is a standard warning, and also a cliché that can be overused. Two measures that move together may be related for several reasons: one causes the other, the reverse, a third factor causes both, the link is selection, or chance. To describe a link responsibly:

- Use **neutral association language** when you have not shown causation: "is associated with", "is linked to", "goes along with", not "causes", "leads to", "boosts" or "protects against".
- Reserve **causal language** for situations with good evidence: randomised trials, well-designed natural experiments, or a convergence of evidence from several kinds of study (plus a plausible mechanism).
- State **possible confounders**: "People who drink more coffee also tend to smoke less, so the pattern may reflect other differences."
- Do not leap from group findings to individual conclusions. A finding that, on average, tall people earn more does not tell you about any particular tall person.

In 1965 the epidemiologist Austin Bradford Hill proposed a list of considerations, now called the **Bradford Hill criteria**, for judging whether an association is likely causal: strength, consistency, specificity, temporality (cause precedes effect), dose-response, plausibility, coherence, experiment and analogy. They are guides for judgement, not a checklist that proves causation, but they model the kind of reasoning that makes causal claims credible.

## Samples, representativeness and bias

A figure is only as good as the sample behind it. When you report a result, say who was measured.

- **Sample size:** "Based on 12 customers" and "based on 12,000" deserve different trust.
- **How the sample was chosen:** A random sample of the population supports generalising to it. A self-selected sample (people who chose to answer an online poll) may differ systematically from everyone else. A famous failure was the 1936 *Literary Digest* poll, which predicted a landslide for Alf Landon over Franklin Roosevelt based on a very large but unrepresentative sample (drawn from telephone directories and car registrations, which skewed wealthy); Roosevelt won decisively.
- **Non-response:** If only a small share replied, the respondents may differ from the rest.
- **Survivorship bias:** Looking only at the successes. A famous example is from World War II, when the statistician Abraham Wald, asked how to armour bombers, pointed out that the bullet holes on returning aircraft showed where planes *could* be hit and still survive, and that armour should go where the returning planes were *not* hit, since planes hit there did not come back. The story is widely retold in this form, with some simplification, but the lesson is sound.
- **Measurement error and definitions:** What counted as a case? Did the definition change?

State limits plainly: "This survey reached 400 current customers, so it may not reflect people who have left."

## Honest charts

A chart is an argument made of ink. Principles for honest ones:

1. **Choose the right chart.** Lines for change over time, bars for comparing amounts across categories, scatterplots for the relationship between two measures, histograms or dot plots for distributions. Avoid pie charts with many slices, and avoid 3D effects, which distort comparison.
2. **Start bar charts at zero.** The length of a bar represents its value, so truncating the axis exaggerates differences. For line charts and scatterplots, a non-zero baseline can be fine, but label it clearly.
3. **Keep scales consistent** between charts that are meant to be compared, and avoid dual axes that can imply a relationship that is not there.
4. **Label directly.** Put labels on the lines or bars, units on axes, a title that states the finding ("Complaints fell by a third after March"), and the source.
5. **Show uncertainty** where it matters: error bars, shaded bands, ranges.
6. **Show the data.** For small groups, plot the individual points rather than only means.
7. **Minimise clutter.** Tufte's "data-ink ratio" principle encourages removing non-informative decoration: heavy gridlines, shadows, backgrounds.
8. **Use colour with purpose**, and consider colour-blind readers (avoid red-green contrasts as the only signal).
9. **Mind the time window.** A selected period can make a trend look like growth or decline. Show enough history to give context.
10. **Say what to notice.** Annotate the key point.

A common pitfall is the **spurious correlation chart**: two unrelated lines that happen to move together, which may look striking and mean nothing. Websites collect amusing examples (such as divorce rates in one state tracking margarine consumption). They are a reminder that visual coincidence is easy to find if you search enough.

## Reading and writing headlines about research

Studies are often reported in the media in simplified and sometimes distorted form. Common problems, and how to avoid creating them:

- **Mice are not men.** Results in cells or animals often do not carry over to humans. Say where the study was done.
- **Single study as breakthrough.** Say whether the result is preliminary, and whether other studies agree.
- **Relative risk with no baseline** (see above).
- **Observational findings with causal verbs.** "Coffee protects against dementia" from a study that only compared coffee drinkers with non-drinkers.
- **Press release exaggeration.** Studies of how health news is produced have found that exaggerations often begin in press releases, not only in the media. If you write press releases, keep claims to what the study shows.
- **Preprints.** A preprint is a paper posted before peer review. It may be good or flawed, and should be labelled as not yet reviewed. Peer review itself is not a guarantee of correctness, but it screens out some problems.
- **Funding and conflicts of interest.** Mention them where relevant. They do not make findings wrong, but readers are entitled to know.
- **Retractions and corrections.** When errors are found, publicise the correction as visibly as the original claim.

When *reading*, apply the questions in Chapter 11: how big, compared with what, how many people, who, how sure, what else could explain it?

## Replication and why caution is warranted

In the 2010s several fields, notably psychology, discovered that many published findings did not hold up when others repeated the experiments. In a large project published in 2015, the Open Science Collaboration attempted to replicate 100 psychology studies, and by various measures only around 36 to 40 percent were judged to have replicated, with effect sizes in the replications generally smaller than in the originals. Other fields have had similar concerns. The causes include small samples, flexible analysis (the garden of forking paths), and a bias toward publishing striking results.

The lesson for communicators is not that science is broken, but that single, small, surprising findings deserve caution, and that sturdier claims are those supported by repeated studies, larger samples, pre-specified methods and consistent results from different approaches. Say so when you report a new result: "This is an early finding from one small study; we would want to see it repeated."

## A checklist for reporting numbers

1. **What is the one thing the audience should take away?**
2. **Is the number in context?** Compared with what, relative to what base?
3. **Absolute and relative risks both given?**
4. **Natural frequencies for probabilities?**
5. **Uncertainty expressed**: a range, and the confidence in the evidence?
6. **Effect size, not only significance?**
7. **Association versus causation: is my verb justified?**
8. **Who was measured, how, and what are the limits?**
9. **Is the chart honest** (zero baseline, clear labels, source)?
10. **Have I said what would change the conclusion?**

## Worked example: a headline made honest

> **Headline:** "Eating processed meat raises bowel cancer risk by 18 percent."
>
> **A more informative version:** "In large studies, people who ate about 50 grams of processed meat a day (about two slices of bacon) had around 18 percent higher relative risk of bowel cancer than those who ate little. For a typical person, whose lifetime risk is about 6 in 100, that means roughly 7 in 100: about one extra case per 100 people who eat processed meat daily over a lifetime. The studies observe people's habits, so other differences between meat-eaters and others may play some part, though the finding is consistent across many studies."

The second version carries the same message, adds the baseline, translates it to natural frequencies, indicates the study type and states the confidence. It is longer, and readers can make an informed choice.

## Key ideas

- Put numbers in context: compare, scale to human size, give the base, round sensibly.
- Give absolute as well as relative risks; use natural frequencies for probabilities and mind base rates.
- Describe averages with spread; use the median for skewed data.
- Express uncertainty with ranges, calibrated terms and a statement of how good the evidence is.
- Report effect size and interval, not just "significant".
- Use association language unless causation is shown; state sample, limits and possible confounders.
- Make charts honest: zero baselines for bars, clear labels, sources and uncertainty.
- Treat single surprising studies as preliminary and say so.

## Practice

1. Take a statistic you have recently quoted and rewrite it with the baseline, an absolute number out of 100 or 1,000, and a range.
2. Find a news story about a study and list what it omits: sample, comparison, effect size, limits.
3. Redraw (or describe) one chart you made so that the axis, labels, title and annotation make the honest point.
