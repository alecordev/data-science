# Asking Good Questions

*Chapter 3 of The Craft of Clear Communication*

The quality of the answer you get depends heavily on the quality of the question you ask. A vague question usually produces a vague answer, a leading question produces agreement rather than information, and a well-aimed question can unlock in thirty seconds what an hour of explanation would not. Asking is a skill, and unlike many communication skills it can be practised in small, low-risk moments.

This chapter covers why people hold back from asking, the main types of question and when each is useful, techniques for finding the real problem behind a stated one, and how to ask well in settings from job interviews to software support to science.

## Why we do not ask

People often hold back from questions for reasons that do not hold up well.

- **Fear of looking ignorant.** Most people feel this, and it is usually wrong in the direction that matters. In a group, if you did not understand something, several others did not either. Asking is frequently a service to the room. Research on workplace "psychological safety" by Amy Edmondson, beginning in the 1990s, found that teams in which people felt safe to ask questions and admit mistakes learned faster and, in her hospital studies, reported more errors, not fewer, because they were willing to surface them.
- **Believing we should already know.** There is a point past which not asking becomes expensive. A new colleague who asks three questions in the first week is seen as engaged. The same person asking the same questions after six months is a bigger problem. The cost of a question rises with time, so ask early.
- **Not wanting to bother people.** Studies of help-seeking suggest that people consistently underestimate how willing others are to help, and overestimate how much asking will annoy them. A good question, made easy to answer, is generally welcome.
- **Not knowing what we do not know.** This is the hardest. We cannot ask about what we have not thought of. Part of the skill of asking is generating questions from structure, which later sections cover.

## Types of question and what each is for

### Open and closed questions

A **closed question** can be answered with yes, no or a short fact: "Did the deployment finish?" "What is your budget?" Closed questions are efficient when you need a specific piece of information or want to confirm something.

An **open question** invites description: "How did the deployment go?" "What are you hoping to achieve?" Open questions are better when you are exploring, when you do not yet know what matters, or when you want the other person to talk.

A good rule: start open, narrow down with closed. "Tell me what happened" and then "What time was that?" gives a fuller picture than starting with a string of yes-or-no questions, which can feel like an interrogation and tends to confirm your assumptions rather than test them.

### Clarifying questions

These check that you understand. Examples: "When you say 'soon', do you mean this week?" "Can you give me an example?" "What does 'done' look like?" Clarifying questions are the cheapest insurance in communication. A thirty-second question before a week of work saves more time than almost any other habit.

### Probing questions

They dig beneath a first answer: "What makes you say that?" "What led you to that conclusion?" "How do you know?" Used with warmth, these help people uncover their own reasoning. Used with a sharp tone, they feel like cross-examination, so pay attention to your delivery. "Help me understand how you got there" is softer than "Why would you think that?" and gets the same information.

### Reflective and summarising questions

"So the main concern is the timeline, is that right?" These double as listening techniques (see Chapter 2).

### Hypothetical and scenario questions

"What would happen if we doubled the volume?" "Suppose the funding fell through, what then?" They let people reason about things that have not happened and reveal assumptions.

### Leading and loaded questions: handle with care

A **leading question** suggests the answer you want: "You agree this is the better design, don't you?" A **loaded question** contains an assumption the other person may not accept: "Why did you ignore the safety guidance?" Both tend to produce defensiveness or false agreement. In research interviews, customer discovery, and eyewitness testimony, they are a well-known source of bad data. Elizabeth Loftus's studies of eyewitness memory in the 1970s showed that changing a single verb in a question (asking how fast cars were going when they "smashed into" each other, instead of when they "hit") changed the speed estimates people gave. The wording of the question altered the memory reported.

To avoid this, ask neutrally: "What do you think of the design?" or "How did the safety guidance factor in?"

## The question behind the question

When someone asks you for something, the first request may not be the real need. A well-known example in software circles is the **XY problem**: a person wants to achieve X, thinks the way to do it is Y, and asks about Y. Helpers spend time on Y, which turns out to be a bad route to X.

Example:

> **Asker:** How do I get the last three characters of a filename in a shell script?
>
> **Helper:** What are you trying to do with them?
>
> **Asker:** I want to get the file extension.
>
> **Helper:** Then take everything after the last dot, since extensions are not always three characters. For example, in bash, `${filename##*.}`.

The helper's question, "What are you trying to do?", revealed that the goal was X (the extension), not Y (the last three characters). The same applies to everyday requests: "Can you send me last year's report?" might really mean "I need last year's figures to compare" and a link to a dashboard would serve better.

### The five whys

A technique from industrial problem-solving, popularised by Toyota, is to ask "why?" repeatedly, usually around five times, until you reach a root cause. Example:

1. The website was down. *Why?* The server ran out of memory.
2. *Why?* A new feature loaded the full table into memory.
3. *Why?* The developer was unaware the table had grown to millions of rows.
4. *Why?* There is no test using realistic data volumes.
5. *Why?* Nobody owns the test environment.

The last answer is organisational, not technical, and fixing it prevents the whole class of problem, while fixing only the first answer would solve a single incident. The technique has limits: causes are often multiple, not a single chain, and the answers depend on who is asked. Use it as a prompt for thinking, not a guarantee of truth. In conversations with people, repeating "why?" can sound accusatory, so vary the phrasing: "What led to that?" "What was behind that decision?"

## Preparing good questions

### Start from the purpose

Before asking, know why you want the answer and what you will do with it. This helps you select what to ask and avoid collecting irrelevant detail.

### Use a structure to find gaps

You do not have to wait for inspiration. A few checklists generate questions on demand:

- **Who, what, when, where, why, how.** Which of these is missing from your picture?
- **Current state, desired state, gap.** Where are we, where do we want to be, and what is in the way?
- **Inputs, process, outputs.** What goes in, what happens, what comes out?
- **Best case, worst case, most likely case.** Especially for estimates and risks.
- **What would make this fail?** A **pre-mortem**, proposed by the psychologist Gary Klein, asks people to imagine the project has failed a year from now and to explain why. It brings out concerns that politeness suppresses in ordinary planning meetings.

### Make questions easy to answer

If you ask someone for help, make their job simple.

- Be specific: "Could you tell me whether the invoice was paid on the 3rd?" is easier than "What's going on with the invoice?"
- Give context: say what you have already tried or looked at.
- Offer a default: "Unless you tell me otherwise, I'll assume we use the March figures."
- Say what you need and by when.
- Ask one thing at a time. A message with five questions often receives an answer to one.

Compare:

> **Weak:** "The thing doesn't work. Any ideas?"
>
> **Stronger:** "I'm running the export script from the README on Windows 11 with Python 3.12. It stops at step 3 with `PermissionError: [Errno 13]`. I've tried running as administrator and moving the folder out of OneDrive. Could the output path be locked by another process? The full error output is below."

The second message can be answered by a stranger in minutes. The first needs several rounds of clarification first. This is the basis of the advice in any good help forum: describe what you expected, what happened, and what you have tried.

## Asking in specific settings

### Interviews and research

When interviewing a person (for a job, a news piece, or user research), the main errors are leading questions and asking about hypotheticals when the past would be more reliable. People are poor at predicting their future behaviour: "Would you use this product?" produces optimistic answers. "Tell me about the last time you had this problem and what you did" produces facts. The same advice applies for hiring: asking about specific past situations ("Tell me about a time you disagreed with a colleague and how it ended") tends to be more informative than asking about hypothetical behaviour.

After a question, wait. Interviewees often fill silence with the most useful detail.

### Teaching and learning

Questions are one of the best teaching tools. Research on the **testing effect** by Henry Roediger and Jeffrey Karpicke (2006) found that retrieving information from memory, for example by answering questions, produced better long-term retention than rereading the same material for the same amount of time. If you are a teacher, ask questions that require explanation ("Why does this happen?") and not just recall. If you are a learner, ask yourself questions after reading, and test yourself without looking at notes.

The Socratic method, used since ancient Greece, builds on this: a teacher guides the learner to discover a conclusion or a contradiction by asking a sequence of questions. It works best when the teacher is sincerely curious about the answer and not leading the student toward a predetermined point.

### Meetings

Good questions in meetings clarify decisions: "What decision do we need to make today?" "Who owns this?" "What is the deadline?" "What would we need to see to change our minds?" A good chair asks "Who has not spoken yet?" or "Who sees this differently?" to prevent a few people dominating. When asking a question that might sound critical, frame it as seeking understanding: "Help me see how this fits with the Q3 target" lands better than "That doesn't fit with the Q3 target."

### Customer support and troubleshooting

Triage questions should narrow quickly: What were you trying to do? What did you expect? What happened instead? When did it start? What changed recently? Can you reproduce it? Does it happen for everyone or just you? The last two split problems into those caused by your environment and those caused by the system.

### Science and technical work

In scientific contexts, good questions are specific enough to be tested. "Does exercise help?" is too broad. "Among adults over 65, does 30 minutes of walking, five days a week for 12 weeks, change resting blood pressure compared with no change in activity?" can be answered with a study. Chapter 11 explains how to move from vague curiosity to a testable question. A useful set of questions for evaluating any claim: What is the claim? What is the evidence? Compared with what? How big is the effect? How sure are we? What else could explain it?

## Questions that signal respect, and questions that undermine

Tone matters as much as words. The same content can be a sincere inquiry or a hidden attack:

| Hidden attack | Genuine inquiry |
|---|---|
| "Did you even read the brief?" | "Which parts of the brief were unclear?" |
| "Why would anyone do it that way?" | "What was the thinking behind that approach?" |
| "Are you sure?" (said sharply) | "How confident are you, and what would change that?" |
| "Don't you think you should...?" | "What would it take to...?" |

Genuine inquiry assumes the other person has reasons worth hearing. If you find yourself unable to ask without sarcasm, you are probably not asking a question; you are making a statement. Say the statement directly instead, and own it: "I'm worried the brief wasn't clear, because the output doesn't match what I expected."

## Common mistakes

- **Stacking several questions in one breath.** The listener answers the easiest or the last.
- **Asking questions that are really opinions.** "Wouldn't it be better if..." is a suggestion. Say so.
- **Not listening to the answer.** If you have your next question ready regardless of what you hear, you are performing an interview.
- **Asking only when stuck.** Frequent small questions are better than rare large ones.
- **Never asking for the reason behind a request.** "What's this for?" is one of the highest-value questions you can ask a colleague who has handed you a task.

## Key ideas

- Start with open questions and narrow with closed ones.
- Ask what someone is trying to achieve before helping with how they plan to do it.
- Use structure (who/what/when, best/worst/likely, pre-mortems) to generate questions.
- Make questions easy to answer: be specific, give context, say what you tried.
- Avoid leading and loaded wording; it changes the answer.
- Ask early. The cost of not knowing grows over time.

## Practice

1. Rewrite a question you recently asked so that it is specific, includes context and asks for one thing.
2. Next time someone gives you a task, ask "What is this for?" and note how the answer changes your approach.
3. Take a belief you hold strongly and write five questions that a curious sceptic might ask about it.
