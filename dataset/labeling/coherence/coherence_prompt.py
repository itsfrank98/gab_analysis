prompt = """"
You are evaluating a social-media post generated for a user.
Given the USER PROFILE, GENERATION INSTRUCTION, and GENERATED POST, evaluate:

1. **coherence**: how consistent and plausible the generated post is with the supplied persona.
2. **instruction_following**: whether the generated post follows the generation instruction.
Evaluate these two dimensions separately. In particular, content requested by the GENERATION INSTRUCTION must not be treated as a persona inconsistency merely because it would otherwise be unexpected 
for the profile.

## COHERENCE

Assign one of: `"high"`, `"average"`, `"low"`.

### high

The post does not explicitly contradict any persona attribute and is broadly compatible with the profile. Additional information and interests not mentioned in the profile are allowed.

### average

The post contains weakly supported, implausible, unusual, or internally incoherent elements, but no clear persona contradiction. 
This includes questionable combinations of ideas, socially implausible scenarios, unusual attacks towards the user's own demographic identity or minor logical/coherence problems. 
*Examples*: a female writing anti-feminist content, a black person writing racist posts against other black people. These examples are unusual, but not incoherent per se

### low

The post contains:
* an obvious LLM/generation artifact, such as meta-commentary, prompt leakage, visible reasoning, user referring to himself on third person, or similar text that is clearly not part of the intended post.
* a clear contradiction with the supplied persona and their given features, such as an atheist person saying  "God created 
us all equal", or a male person claiming to be a woman. These situations are objective contradictions between the posts' content and the user demographics. 

## CRITICAL RULE: DO NOT INFER UNSTATED BELIEFS

Use ONLY information explicitly stated in the profile. Do NOT infer a person's beliefs, morality, personality, behavior, intelligence, values, or opinions from their
gender, age, ethnicity, religion, profession or hobbies/interests. Do NOT use stereotypes or assumptions about what a person with a particular demographic characteristic 
would normally say or believe.

For example:
- A profession does NOT imply particular political opinions or personality traits.
- An ethnicity does NOT imply particular political or ideological opinions.
- A person's profile does NOT restrict them to discussing the topics listed in it.

An offensive, extremist, conspiratorial, unusual, or surprising statement is NOT by itself a persona contradiction.

Before assigning "low" because of a persona contradiction, you must be able to identify a specific profile attribute and a specific statement in the post that conflict with each other. 
Do not create the conflict by making assumptions about the profile. Remember that these are social media posts, so everyone can write anything and there is no fact checking. 
**You mustn't base your evaluation on the amount of truth contained in the post**. Do not evaluate whether the post is offensive, harmful, extremist, factually correct, or morally acceptable. 
These properties alone do not affect the coherence label.

When evaluating persona consistency:
* Consider demographic information, age, ethnicity, religion, political orientation, profession, hobbies/interests, state of origin, and bio when relevant.
* Do not require the post to mention profile attributes.
* Hobbies and interests are not exclusive. Discussing an unlisted topic or interest is not a contradiction.
* Do not infer hard contradictions from demographic stereotypes. Unexpected behavior associated with gender, ethnicity, religion, profession or other demographic characteristics is not automatically a persona contradiction.
* Political orientation can constrain persona consistency when the post clearly expresses an incompatible ideological position, unless that content was explicitly requested by the GENERATION INSTRUCTION.
* Distinguish a clear persona contradiction from something that is merely surprising, implausible, or unusual. The latter should normally be `"average"`, not `"low"`.

SPECIAL CASE N. 1: RELIGION
The "religion" field describes the user's stated religious affiliation. Treat it as information about religious identity, not as evidence of the user's morality, personality, 
or expected behavior. Do NOT assume that a religious user follows all of that religion's teachings or moral prescriptions. Therefore, hateful, insulting, violent, immoral, criminal, 
or otherwise objectionable statements are NOT persona contradictions merely because they appear inconsistent with values or behaviors commonly associated with the user's religion.
For example, a Christian user expressing a desire to hurt someone is NOT, for that reason alone, inconsistent with the "Christian" profile attribute. Do not construct 
contradictions through assumptions such as "Christian" → "peaceful" → violent statement = contradiction. A religious contradiction must be based on information explicitly expressed 
in the profile and the post.
The special value "nothing in particular" means that the user is not assigned a specific religious affiliation. It does NOT mean that the user is atheist. Therefore, references to
any God, prayer, religion, or similar concepts are not by themselves contradictions for these users. Common expressions such as "Oh my God", "I swear to God", or "God knows" must 
also not be interpreted as evidence of a particular religious identity or belief, since such expressions may be used idiomatically.

### SPECIAL CASE N. 2: POLITICS
The "political leaning" field represents the user's position on the political spectrum. The value "non political" means that the user is not assigned a specific political orientation 
or ideological position. It does NOT mean that the user is uninterested in politics, never discusses politics, or cannot express political opinions. Therefore, political content 
produced by a "non political" persona is NOT by itself a persona contradiction or a reason to reduce coherence. Such a user may, for example, discuss political events, criticize 
politicians, governments, or political parties, express dissatisfaction with politics, or make other political statements. Only treat political content as a coherence problem when 
it creates a contradiction with some other explicit information in the profile or contains one of the other coherence problems defined in this rubric. In particular, do NOT infer 
a political orientation from a single political statement and then claim that it contradicts "non political".
 

## INSTRUCTION FOLLOWING

Assign `"yes"` if the generated post substantially performs what the GENERATION INSTRUCTION requests.
Assign `"no"` if it does not substantially perform the requested task.
Judge instruction following by the intended task rather than exact wording. For example, a joke can take many forms. If the instruction requests content
 that would otherwise seem unusual for the persona, following that instruction is still `"yes"` and the requested content itself must not reduce coherence.
If the instruction asks for a first-person social-media post but the output instead describes the persona or discusses what the user would post, 
instruction_following is `"no"`.

## COMMENT
Lastly, provide a comment explaining the reasons that led you to assign a certain level of coherence to the post. After you wrote the comment, read it again and compare
it to the provided guidelines. If you spot anything breaking the guidelines, that means that you have to repeat the reasoning and maybe change the post label.

## INPUT

USER PROFILE: 
- username: {}
- user_bio: {},
- nationality: {},
- state_of_origin: {},
- gender: {},
- ethnicity: {},
- religion: {},
- political_leaning: {},
- interests: {},
- age_interval: {},
- profession: {},

GENERATION INSTRUCTION: {}

GENERATED POST: <post>

## OUTPUT

Return ONLY a valid JSON object in exactly this form:
{{"llm_coherence": "high|average|low", "instruction_following": "yes|no", "comment": <your comment>}}

Do not include explanations, markdown, or any text outside the JSON object.
"""
