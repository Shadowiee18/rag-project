A student asks a question to the study assistant of their university programme. Below is one part of one page of
the programme's course website. Does this part contain the answer for THIS student?

The student: $asker
The question: "$question"
The page: "$title" (part $part of $parts)

Say "yes" only when this text itself answers the question (or a clearly needed part of it) for this student and this
date. Say "no" when it is about something else, another block or year, or only mentions the topic.

Reply with JSON only, no other text:
{"answers": "yes", "quote": "the words in the text that answer it, copied exactly, at most 25 words"}
or {"answers": "no", "quote": ""}

The text:
<<<
$text
>>>
