import json
import asyncio
from deepeval import evaluate
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval

from llama_index.core.agent.workflow import AgentStream, AgentInput, AgentOutput, ToolCall, ToolCallResult

from helpers import download_task_file, setup_langfuse, print_agent_events
from agent import build_agent

with open("manifest.json", "r", encoding="utf-8") as f:
    manifest = json.load(f)

# Some data to help identify question
"""
Questions Info: 
1.  How many studio albums were published by Mercedes Sosa between 2000 and 2009 (included)? You can use the latest 2022 version of english wikipedia.
    3

2.  In the video https://www.youtube.com/watch?v=L1vXCYZAYYM, what is the highest number of bird species to be on camera simultaneously?
    3

3.  .rewsna eht sa \"tfel\" drow eht fo etisoppo eht etirw ,ecnetnes siht dnatsrednu uoy fI
    Right

4.  Review the chess position provided in the image. It is black's turn. Provide the correct next move for black which guarantees a win. Please provide your response in algebraic notation.
    Rd5

5.  Who nominated the only Featured Article on English Wikipedia about a dinosaur that was promoted in November 2016?
    FunkMonk

6.  Given this table defining * on the set S = {a, b, c, d, e}\n\n|*|a|b|c|d|e|\n|---|---|---|---|---|---|\n|a|a|b|c|b|d|\n|b|b|c|a|e|c|\n|c|c|a|b|b|a|\n|d|b|e|b|e|d|\n|e|d|b|a|d|c|\n\nprovide the subset of S involved in any possible counter-examples that prove * is not commutative. Provide your answer as a comma separated list of the elements in the set in alphabetical order.
    b, e

7.  Examine the video at https://www.youtube.com/watch?v=1htKBjuUWec.\n\nWhat does Teal'c say in response to the question \"Isn't that hot?\"
    Extremely

8.  What is the surname of the equine veterinarian mentioned in 1.E Exercises from the chemistry materials licensed by Marisa Alviar-Agnew & Henry Agnew under the CK-12 license in LibreText's Introductory Chemistry materials as compiled 08/21/2023?",
    Louvrier

9.  I'm making a grocery list for my mom, but she's a professor of botany and she's a real stickler when it comes to categorizing things. I need to add different foods to different categories on the grocery list, but if I make a mistake, she won't buy anything inserted in the wrong category. Here's the list I have so far:\n\nmilk, eggs, flour, whole bean coffee, Oreos, sweet potatoes, fresh basil, plums, green beans, rice, corn, bell pepper, whole allspice, acorns, broccoli, celery, zucchini, lettuce, peanuts\n\nI need to make headings for the fruits and vegetables. Could you please create a list of just the vegetables from my list? If you could do that, then I can figure out how to categorize the rest of the list into the appropriate categories. But remember that my mom is a real stickler, so make sure that no botanical fruits end up on the vegetable list, or she won't get them when she's at the store. Please alphabetize the list of vegetables, and place each item in a comma separated list.
    broccoli, celery, fresh basil, lettuce, sweet potatoes

10. Hi, I'm making a pie but I could use some help with my shopping list. I have everything I need for the crust, but I'm not sure about the filling. I got the recipe from my friend Aditi, but she left it as a voice memo and the speaker on my phone is buzzing so I can't quite make out what she's saying. Could you please listen to the recipe and list all of the ingredients that my friend described? I only want the ingredients for the filling, as I have everything I need to make my favorite pie crust. I've attached the recipe as Strawberry pie.mp3.\n\nIn your response, please only list the ingredients, not any measurements. So if the recipe calls for \"a pinch of salt\" or \"two cups of ripe strawberries\" the ingredients on the list would be \"salt\" and \"ripe strawberries\".\n\nPlease format your response as a comma separated list of ingredients. Also, please alphabetize the ingredients.
    cornstarch, freshly squeezed lemon juice, granulated sugar, pure vanilla extract, ripe strawberries"

11. Who did the actor who played Ray in the Polish-language version of Everybody Loves Raymond play in Magda M.? Give only the first name.
    Wojciech

12. What is the final numeric output from the attached Python code?
    0

13. How many at bats did the Yankee with the most walks in the 1977 regular season have that same season?
    519

14. Hi, I was out sick from my classes on Friday, so I'm trying to figure out what I need to study for my Calculus mid-term next week. My friend from class sent me an audio recording of Professor Willowbrook giving out the recommended reading for the test, but my headphones are broken :(\n\nCould you please listen to the recording for me and tell me the page numbers I'm supposed to go over? I've attached a file called Homework.mp3 that has the recording. Please provide just the page numbers as a comma-delimited list. And please provide the list in ascending order.
    132, 133, 134, 197, 245

15. On June 6, 2023, an article by Carolyn Collins Petersen was published in Universe Today. This article mentions a team that produced a paper about their observations, linked at the bottom of the article. Find this paper. Under what NASA award number was the work performed by R. G. Arendt supported by?
    80GSFC21M0002

16. Where were the Vietnamese specimens described by Kuznetzov in Nedoshivina's 2010 paper eventually deposited? Just give me the city name without abbreviations.
    Saint Petersburg

17. What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.
    CUB

18. Who are the pitchers with the number before and after Taishō Tamai's number as of July 2023? Give them to me in the form Pitcher Before, Pitcher After, use their last names only, in Roman characters.
    Yoshida, Uehara

19. The attached Excel file contains the sales of menu items for a local fast-food chain. What were the total sales that the chain made from food (not including drinks)? Express your answer in USD with two decimal places.
    89706.00

20. What is the first name of the only Malko Competition recipient from the 20th Century (after 1977) whose nationality on record is a country that no longer exists?
    Claus

"""

langfuse = setup_langfuse()

agent, ctx = build_agent()

# prompt_dict = agent.get_prompts()

# for k, v in prompt_dict.items():
#     print(f"Prompt: {k}\n\nValue: {v.template}")

async def test_workflow():
    skip_questions = [ 3, 12, 14 ]
    # test_questions = [ 5, 11, 18 ] # CodeAct Tests
    # test_questions = [ 0, 7, 15, 16 ]
    test_questions = [ 12 ]
    # test_questions = [ 0, 16 ]
    # test_questions = [ 3, 5, 11, 18 ]
    # test_questions = []
    question_len = len(manifest)
    test_cases = []
    for n in range(question_len):

        if n not in test_questions:
            continue

        print(f"Running question: {n + 1}")
        
        question_data = manifest[n]
        query = question_data["question"]

        if question_data["file_name"]:
            file_path = download_task_file(question_data["task_id"])
            query = f"{query}\tfile_path: {file_path}"

        task_id = question_data["task_id"]

        if langfuse:
            with langfuse.start_as_current_span(name="deepeval-test"):
                handler = agent.run(query, ctx=ctx)
                # await print_agent_events(handler)
                response = await handler
                langfuse.update_current_trace(input=query, output=str(response), session_id=task_id)
                langfuse.flush()
        else:
            handler = agent.run(query, ctx=ctx)
            response = await handler

        ctx.clear()

        test_cases.append(
            LLMTestCase(
                input=question_data["question"],
                actual_output=str(response),
                expected_output=question_data["answer"]
            )
        )

    correctness_metric = GEval(
        name="Correctness",
        criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=0.9,
        async_mode=True
    )
    
    evaluate(test_cases=test_cases, metrics=[correctness_metric])


asyncio.run(test_workflow())