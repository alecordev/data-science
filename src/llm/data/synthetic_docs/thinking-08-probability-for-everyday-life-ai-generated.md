# Probability for Everyday Life

*Chapter 8 of Thinking It Through*

Life is full of uncertainty: whether it will rain, whether the train will be late, whether a medical test result means what you fear, whether a bet is worth taking. Probability is the language for talking about that uncertainty precisely. You do not need advanced mathematics to benefit. A few ideas, applied carefully, can protect you from common mistakes and help you make sound choices.

This chapter introduces probability as a number between 0 and 1, shows how to calculate chances for simple events, combine events with "and" and "or", reason about conditional probability and false positives, compute expected values, and avoid the classic traps such as the gambler's fallacy and the base-rate error.

## What a probability is

A **probability** measures how likely an event is, on a scale from 0 (impossible) to 1 (certain). It can also be expressed as a percentage (0 to 100 percent), or as odds, or as a frequency ("1 in 4").

- A fair coin landing heads: 1/2, or 0.5, or 50 percent.
- Rolling a 6 on a fair die: 1/6, about 0.167, or about 16.7 percent.
- Drawing a heart from a standard 52-card deck: 13/52, which is 1/4, or 25 percent.

For events with equally likely outcomes:

**Probability = number of favourable outcomes divided by total number of outcomes.**

There are other uses of the word. Sometimes a probability describes the long-run frequency of something that happens repeatedly (the proportion of heads in many coin tosses). Sometimes it describes a degree of belief ("I'd say there's a 70 percent chance the project is finished on time"). Both can be used with the same rules.

### Complement: the probability that something does not happen

The probabilities of an event and its opposite add to 1. If the chance of rain is 0.3, the chance of no rain is 0.7. This is often the easiest route: "the probability of at least one" equals 1 minus "the probability of none".

## Counting outcomes

To find probabilities by counting, you often need to count the possibilities. Two tools help.

- **The multiplication principle.** If one choice can be made in m ways and a second in n ways, together there are m times n ways. 3 shirts and 4 trousers give 12 outfits. Two dice have 6 times 6, which is 36 outcomes.
- **Lists and tables.** For small cases, list them. For two dice, a 6 by 6 table shows all 36 outcomes. The sum 7 appears 6 times (1 and 6, 2 and 5, 3 and 4, 4 and 3, 5 and 2, 6 and 1). The probability of a sum of 7 is 6/36, which is 1/6. Sums of 2 and 12 each appear only once, so 1/36. The distribution of the sum peaks at 7.

*Example.* Two coins are tossed. The outcomes are HH, HT, TH, TT. The probability of exactly one head is 2/4, which is 1/2 (not 1/3, as people who think "0, 1 or 2 heads" are equally likely would say). The three categories are not equally likely, because "one head" can happen in two ways.

## Combining events

### "And" for independent events: multiply

Two events are **independent** if one does not affect the chance of the other. Coin tosses are independent. For independent events, the probability of both is the product.

*Example.* Probability of two heads in a row: 1/2 times 1/2, which is 1/4. Probability of rolling a 6 and then another 6: 1/6 times 1/6, which is 1/36. Probability of three sixes in a row: 1/216.

### "Or" for mutually exclusive events: add

Events are **mutually exclusive** if they cannot both happen. For these, the probability of either is the sum.

*Example.* Rolling a 1 or a 2: 1/6 plus 1/6, which is 2/6, which is 1/3.

### "Or" in general

If events can overlap, subtract the overlap, or you count it twice:

P(A or B) = P(A) + P(B) minus P(A and B).

*Example.* Drawing a card that is a heart or a king. Hearts: 13/52. Kings: 4/52. Overlap (the king of hearts): 1/52. Total: (13 plus 4 minus 1)/52, which is 16/52, which is about 30.8 percent.

### "At least one": use the complement

*Example.* What is the chance of at least one 6 in four rolls of a die? The chance of no 6 on one roll is 5/6. For four rolls, (5/6) to the 4th is 625/1,296, about 0.482. So the chance of at least one 6 is 1 minus 0.482, which is 0.518, or about 51.8 percent. This was a famous problem in the history of probability (a version was studied by the Chevalier de Méré in the 17th century).

*Example.* A component fails with probability 2 percent in a year. If you have 10 independent components, the chance that at least one fails is 1 minus 0.98 to the 10th. 0.98 to the 10th is about 0.817. So the chance is about 18.3 percent, much more than the 2 percent for a single component. When many small risks add up, the overall risk can be substantial.

### Beware: events are often not independent

Two rain days in a row are not independent, since weather is persistent. Two failures of components from the same batch, or two accidents caused by the same bad road, are linked. Multiplying probabilities when events are dependent gives wrong answers, often too small. Always ask: **does knowing that one happened change the chance of the other?**

## Conditional probability

The **conditional probability** of A given B is the probability of A when you already know B has happened. It is written P(A given B).

*Example.* A bag has 5 red and 3 blue marbles. You draw one without looking, keep it, and draw a second. What is the chance both are red? First red: 5/8. Given that the first was red, 4 reds remain among 7 marbles, so the second is red with probability 4/7. Both red: 5/8 times 4/7, which is 20/56, which is 5/14, about 35.7 percent. If you had replaced the first marble, it would be 5/8 times 5/8, which is 25/64, about 39 percent. The draws without replacement are dependent.

The general rule: P(A and B) = P(A) times P(B given A).

### Conditional probabilities are not symmetric

P(A given B) is usually different from P(B given A). The probability that a person is a basketball player, given that they are very tall, is small (most tall people do not play professionally). The probability that a professional basketball player is tall, given that they are a basketball player, is high. Mixing these up is a common mistake in news reports and in courtrooms (where it is known as the prosecutor's fallacy: confusing the probability of the evidence given innocence with the probability of innocence given the evidence).

## Base rates and false positives: the most important example

Suppose a disease affects 1 percent of the people in a certain group. A test correctly detects the disease 90 percent of the time (**sensitivity**). It also gives a false positive for 9 percent of healthy people (so the **specificity** is 91 percent). You test positive. How likely are you to have the disease?

Most people guess around 90 percent. Let us compute using natural frequencies. Imagine 10,000 people.

- 1 percent have the disease: 100 people.
- The test finds 90 percent of them: 90 true positives.
- 9,900 do not have the disease. 9 percent of them test positive: 891 false positives.
- Total positives: 90 plus 891, which is 981.
- Of those, 90 truly have the disease: 90/981, which is about 9.2 percent.

So a positive result means only about a 9 percent chance of having the disease. The reason is the **base rate**: the disease is rare, so most positives come from the large healthy group. Ignoring the base rate is called the **base-rate fallacy**.

How can the result change?

- If the disease were more common, say 10 percent of the group, then out of 10,000 people: 1,000 diseased, 900 true positives; 9,000 healthy, 810 false positives. The chance given a positive is 900 out of 1,710, which is about 52.6 percent.
- If the test were better (specificity 99 percent, so 1 percent false positive rate) and the base rate 1 percent: 90 true positives and 99 false positives: 90/189, which is about 47.6 percent.

The lesson is that **the meaning of a positive test depends on how common the condition is among people like you.** It is why screening tests for rare conditions produce many false alarms, and why a positive result is usually followed by a second, more accurate test.

The same logic applies outside medicine: spam filters, fraud alerts, security screening. If one transaction in 1,000 is fraudulent and an alert system flags 95 percent of frauds but also 2 percent of honest transactions, then in 100,000 transactions: 100 frauds, 95 caught; 99,900 honest, 1,998 flagged. Out of 2,093 alerts, only 95 (4.5 percent) are real fraud. Many alerts will be false.

### Bayes' rule, briefly

The calculation above is Bayes' rule in disguise. In words: **the probability of a hypothesis after seeing evidence depends on its probability before (the prior) and on how much more likely the evidence is if the hypothesis is true than if it is false.** You do not need the formula to use it: build a table of natural frequencies as above.

## Expected value

The **expected value** (EV) of a gamble or decision is the long-run average: sum, over all outcomes, of outcome value times probability.

*Example 1.* A game: you roll a die and win 6 euros if you roll a 6, nothing otherwise. Expected winnings: 6 times 1/6 plus 0 times 5/6, which is 1 euro. If the entry costs 1.50 euros, you lose 0.50 euros per game on average. If it costs 0.80, you gain 0.20 on average.

*Example 2.* A repair: you can pay 30 euros for a fault check. If the part has failed (probability 0.25), the check saves you a 200-euro mistaken replacement. Is the check worth it? Expected saving: 0.25 times 200, which is 50 euros, compared with the cost of 30. Yes, on average.

*Example 3: a decision with risk.* Option A: a sure 500 euros. Option B: a 50 percent chance of 1,100 euros and a 50 percent chance of nothing. EV of B is 550, higher than A. But if you can only do it once and cannot tolerate getting nothing, you may prefer A. Expected value is a guide, not the whole story: people reasonably care about risk, especially for large stakes relative to their resources. Insurance, for instance, has a negative expected value for the buyer (the insurer must cover costs and profit) but is rational protection against ruinous losses.

### The long run and the short run

Expected value describes the average over many repetitions. In one trial, the outcome can be far from the average. A casino can rely on the long run because it plays millions of rounds. An individual gambler faces the short run, and variance.

## Common fallacies

### The gambler's fallacy

After a coin lands heads five times in a row, many people feel that tails is "due". It is not. Each toss is independent, and the chance of tails is still 1/2. The coin has no memory. Streaks happen in random sequences more often than people expect. In 100 fair tosses, a run of six or more of the same side is quite likely (more likely than not).

The opposite belief, the "hot hand", the idea that a streak shows that the next result is more likely to continue, is more complicated. In some sports, there may be slight effects, but humans tend to see patterns in random data.

### Representativeness and "unlikely" sequences

HTHTHT and HHHHHH are equally likely as specific sequences from six fair tosses (each is 1/64). The second looks less random but is not less probable. What is unlikely is the category "all the same" compared with "mixed".

### Coincidences

If a one-in-a-million event can happen to any of millions of people each day, some will happen every day. The probability that **something** remarkable happens to **someone** is high, even if the probability that it happens to **you** specifically is tiny. The **birthday problem** shows how intuition fails: in a group of 23 people, there is about a 50 percent chance that at least two share a birthday, and with 70 people, over 99.9 percent. The reason is that there are many pairs: 23 people form 253 pairs.

Compute it: the probability that all 23 birthdays are different is 365/365 times 364/365 times 363/365 and so on down to 343/365, which is about 0.493. So the chance that at least two match is about 0.507.

### Neglecting the denominator

"Four people in the town got ill after eating at the restaurant." How many ate there? If 10,000 people ate there, that is a tiny rate. If 5 people ate there, it is a lot. Always ask for the denominator.

### Confusing risk with severity, and relative with absolute

A risk that doubles from 1 in 10,000 to 2 in 10,000 is still very small, as discussed in Chapter 12 of *The Craft of Clear Communication*. Compare absolute risk, and consider how bad the outcome is.

### The Monty Hall problem

A famous puzzle: on a game show, you choose one of three doors. Behind one is a car, behind the others goats. The host, who knows where the car is, opens one of the other doors, revealing a goat. He asks whether you wish to switch to the remaining door. Should you?

Yes. Your first choice has a 1/3 chance of being right. The host's action does not change that. So the remaining door has a 2/3 chance. Switching wins 2 times out of 3.

To see why, list the cases. Suppose you pick door 1. If the car is behind 1 (probability 1/3), the host opens 2 or 3, and switching loses. If the car is behind 2 (1/3), the host must open 3, and switching to 2 wins. If the car is behind 3 (1/3), the host must open 2, and switching to 3 wins. Switching wins in 2 of 3 equally likely cases. The key is that the host's choice is not random: he never opens the car door.

Many people (including some mathematicians, when the puzzle was published in a magazine column in 1990) found this surprising. If it feels wrong, imagine 100 doors: you pick one, the host opens 98 goat doors, leaving yours and one other. Would you switch? The other door has a 99 percent chance.

## Estimating probabilities from data

When no clear counting argument exists, use **relative frequency**: the fraction of times it happened in similar past cases. If 18 of the last 120 deliveries were late, the chance of a late delivery is about 18/120, which is 15 percent. With small samples, the estimate is uncertain. The more data, the more reliable. Be careful that the past resembles the future.

### Expressing and updating your own uncertainty

You can give probabilities for things that are not repeatable: "I'm 80 percent sure the meeting will be moved." Over time, check whether things you rated 80 percent happen about 80 percent of the time. If not, you are overconfident or underconfident, and you can adjust. This is **calibration** (see Chapter 4 of *The Craft of Clear Communication*).

## A short problem set

1. A bag has 4 red, 3 green and 5 yellow balls. One is drawn at random. What is the probability it is not yellow?
2. Two dice are rolled. What is the probability that the sum is 9 or more?
3. The chance of rain on any given day is 20 percent, independently. What is the chance it rains on at least one of three days?
4. A test for a condition is 95 percent sensitive, 95 percent specific, and the condition affects 2 percent of people. If you test positive, what is the chance you have it?
5. A raffle sells 500 tickets at 2 euros each, with one prize of 300 euros. What is the expected value of a ticket?
6. You draw two cards from a standard deck without replacement. What is the probability both are aces?

### Answers

1. Not yellow: 7 of 12 (4 plus 3), so 7/12, about 58.3 percent.
2. Sums of 9 or more: 9 (4 ways), 10 (3), 11 (2), 12 (1): 10 ways out of 36, which is 5/18, about 27.8 percent.
3. No rain for three days: 0.8 cubed, which is 0.512. At least one: 1 minus 0.512, which is 0.488, or 48.8 percent.
4. Per 10,000 people: 200 have it; 190 test positive. 9,800 do not; 5 percent, which is 490, test positive. Positives: 680. Chance: 190/680, about 27.9 percent.
5. EV = 300 times 1/500, which is 0.60 euros. The ticket costs 2, so you lose 1.40 euros per ticket on average (the raffle presumably raises money for a cause).
6. 4/52 times 3/51, which is 12/2,652, which is 1/221, about 0.45 percent.

## Key ideas

- A probability is a number from 0 to 1. For equally likely outcomes, it is favourable over total.
- Multiply for independent "and"; add for exclusive "or" (subtract overlap otherwise); use the complement for "at least one".
- Conditional probabilities are not symmetric, and events are often not independent.
- Use natural frequencies to handle false positives, and always consider the base rate.
- Expected value is the long-run average, a guide to decisions but not the whole story for one-off high-stakes choices.
- Avoid the gambler's fallacy, ignore the denominator at your peril, and be wary of coincidences.

## Practice

1. Pick a medical or security test you have heard of, find its sensitivity, specificity and base rate, and work out what a positive result means with natural frequencies.
2. For three predictions you make this week, write down your probability and check afterwards.
3. Simulate the Monty Hall game with three cards and a friend, 30 times, switching every time, then not switching.
