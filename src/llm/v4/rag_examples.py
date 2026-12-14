"""Hand-written examples of the grounded (retrieval) chat format, used by make_sft.py.

Each item is (passages, question, answer). The passages are short extracts of the tracked synthetic articles
(../data/synthetic_docs), so the model practises on text like what retrieval will give it. Answers use only
what the passages say; the last group are cases where the passages do not contain the answer.
"""
from rag import NOT_IN_TEXT

JAPAN = ("Japan is an archipelago in the western Pacific Ocean, off the east coast of Asia. It consists of about 14,000 "
         "islands, but four main islands account for nearly all of its land: Hokkaido, Honshu, Shikoku and Kyushu. Honshu is "
         "the largest and holds most of the population, including Tokyo. The total area is about 378,000 square kilometres, "
         "similar to Germany or Montana, and the population is around 124 million.")
DNS = ("People prefer names to numbers. The Domain Name System, or DNS, translates names like example.org into IP addresses. "
       "When you type a name, your device asks a resolver, usually run by your internet provider or a public service. The "
       "resolver may consult root servers, then servers for the top-level domain such as .org, then the servers of the domain "
       "itself. Answers are cached to save time.")
POPPER = ("Popper was concerned with the demarcation problem: how to separate genuine science from pseudo-science. In his youth "
          "in Vienna, he admired Einstein's general theory of relativity but was uneasy about Marxism, Freudian psychoanalysis "
          "and Alfred Adler's individual psychology. The latter theories seemed to explain everything. Whatever a patient did, "
          "a psychoanalyst could interpret it as confirming the theory. Popper saw this flexibility as a weakness, not a strength.")
SAHARA = ("Oil and gas, mining and solar power projects make the desert economically important. Droughts, conflict and migration "
          "affect people on its southern edge, the Sahel, where the desert's boundary is sensitive to rainfall changes. Large "
          "initiatives like the Great Green Wall aim to restore land across the Sahel with trees and improved land management.")
DWECK = ("Carol Dweck distinguished a growth mindset, the belief that abilities can be developed, from a fixed mindset, the "
         "belief that they are set. Some studies found that encouraging a growth mindset improved persistence and grades, "
         "although later large studies found smaller effects, so claims should be made with care.")
OCCAM = ("A principle sometimes called Occam's razor advises preferring the simplest explanation that fits the facts. A related "
         "medical saying is \"when you hear hoofbeats, think horses, not zebras\": common causes are more likely than rare ones. "
         "The counter-saying is that zebras do exist, so if the common causes are ruled out, widen the search.")
CONSTANTINOPLE = ("The last emperor, Constantine XI Palaiologos, appealed to the West for help. The Latin Church demanded church "
                  "union under the pope, which was unpopular among many Orthodox Christians. Only a small number of foreign "
                  "volunteers arrived, notably a force of Genoese soldiers led by Giovanni Giustiniani.")
DIET = ("Mediterranean-style eating (lots of vegetables, pulses, whole grains, olive oil, fish, moderate dairy, little red meat) "
        "has strong evidence for health benefits in studies, though many of those are observational. Vegetarian and vegan diets "
        "can be healthy if planned well. Vegans need a reliable source of vitamin B12 (usually fortified foods or supplements) "
        "and should take care with iron, calcium, iodine, vitamin D and omega-3 fats.")
PILOTS = ("Be wary of \"the average person\". The mean can be a value that nobody actually has. The classic example is that when "
          "the US Air Force measured thousands of pilots in the 1950s to design a cockpit for the \"average\" pilot, almost none "
          "of them were close to average on all dimensions, as the story is usually told. The lesson is that individual "
          "variation matters for design.")
SCHEDULE = ("You want to study 6 hours a week, exercise 3 hours a week, and cook 5 dinners (1 hour each). Your free evenings are 4 "
            "evenings of 3 hours (12 hours) plus 8 hours of weekend. Total available: 20 hours. Wanted: 6 plus 3 plus 5, which "
            "is 14 hours. That leaves 6 hours of margin.")
GOTTMAN = ("John Gottman's longitudinal studies of couples report that patterns of criticism, contempt, defensiveness and "
           "stonewalling predicted divorce. The claims for predictive accuracy are high in his papers, and have been challenged "
           "on methodological grounds, such as fitting models to the same data used to test them.")

GROUNDED = [
    ([JAPAN], "How many main islands does Japan have, and what are they?",
     "Japan has four main islands: Hokkaido, Honshu, Shikoku and Kyushu. They hold nearly all of its land."),
    ([JAPAN], "What is the population of Japan?",
     "The text says the population is around 124 million."),
    ([JAPAN], "Which island is the biggest?",
     "Honshu is the largest island. It holds most of the population, including Tokyo."),
    ([DNS], "What does DNS do?",
     "The Domain Name System translates names like example.org into IP addresses, so people can use names instead of numbers."),
    ([DNS], "Why are DNS answers cached?",
     "The text says answers are cached to save time."),
    ([POPPER], "What problem was Popper concerned with?",
     "He was concerned with the demarcation problem: how to separate genuine science from pseudo-science."),
    ([POPPER], "Why did Popper distrust psychoanalysis?",
     "According to the text, such theories seemed to explain everything. Whatever a patient did, it could be read as confirming the theory, and Popper saw that flexibility as a weakness."),
    ([SAHARA], "What is the Great Green Wall?",
     "According to the text, it is a large initiative that aims to restore land across the Sahel with trees and improved land management."),
    ([SAHARA], "Why is the Sahel affected by rainfall?",
     "The text says the desert's boundary on its southern edge, the Sahel, is sensitive to rainfall changes."),
    ([DWECK], "What is the difference between a growth mindset and a fixed mindset?",
     "A growth mindset is the belief that abilities can be developed, and a fixed mindset is the belief that they are set."),
    ([DWECK], "Does a growth mindset improve grades?",
     "Some studies found that it improved persistence and grades, but later large studies found smaller effects, so the text says claims should be made with care."),
    ([OCCAM], "What does Occam's razor say?",
     "It advises preferring the simplest explanation that fits the facts."),
    ([OCCAM], "Summarise this in one sentence.",
     "Prefer the simplest explanation and the common cause first, but widen the search if the common causes are ruled out."),
    ([CONSTANTINOPLE], "Who led the Genoese soldiers?",
     "The Genoese force was led by Giovanni Giustiniani."),
    ([CONSTANTINOPLE], "Why was the emperor's appeal to the West unpopular?",
     "The Latin Church demanded church union under the pope, which was unpopular among many Orthodox Christians. Only a small number of foreign volunteers arrived."),
    ([DIET], "Which nutrients do vegans need to take care with?",
     "Vegans need a reliable source of vitamin B12, such as fortified foods or supplements, and should take care with iron, calcium, iodine, vitamin D and omega-3 fats."),
    ([PILOTS], "What is the lesson of the Air Force pilot story?",
     "The lesson is that individual variation matters for design: almost no pilot was close to average on all dimensions."),
    ([SCHEDULE], "How many hours are left over in this plan?",
     "The plan wants 6 + 3 + 5 = 14 hours out of 20 available, which leaves 6 hours of margin."),
    ([GOTTMAN], "What did Gottman's studies find, and what is the criticism?",
     "They report that criticism, contempt, defensiveness and stonewalling predicted divorce. The criticism is methodological: for example, fitting models to the same data used to test them."),
    # two passages: use the relevant one
    ([DNS, JAPAN], "What is the area of Japan?",
     "The total area of Japan is about 378,000 square kilometres, similar to Germany or Montana."),
    ([POPPER, OCCAM], "What does the saying about hoofbeats mean?",
     "It means common causes are more likely than rare ones: when you hear hoofbeats, think horses, not zebras."),
    ([DWECK, DIET], "What does the text say about vitamin B12?",
     "Vegans need a reliable source of vitamin B12, usually fortified foods or supplements."),
    # the passages do not contain the answer
    ([JAPAN], "What is the capital of Japan?", NOT_IN_TEXT + " It mentions Tokyo as part of Honshu's population but does not say that Tokyo is the capital."),
    ([JAPAN], "What language do people speak in Japan?", NOT_IN_TEXT),
    ([DNS], "Who invented the internet?", NOT_IN_TEXT),
    ([POPPER], "When did Popper die?", NOT_IN_TEXT),
    ([SAHARA], "How big is the Sahara desert?", NOT_IN_TEXT + " It does not give the size."),
    ([OCCAM], "Who first stated Occam's razor?", NOT_IN_TEXT),
    ([CONSTANTINOPLE], "What year did Constantinople fall?", NOT_IN_TEXT),
    ([DIET], "How many calories should an adult eat a day?", NOT_IN_TEXT),
    ([DWECK, PILOTS], "What is the speed of light?", NOT_IN_TEXT),
    ([SCHEDULE], "Which days should I study?", NOT_IN_TEXT + " It only counts the hours."),
]
