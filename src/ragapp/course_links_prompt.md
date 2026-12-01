You read part of a page from a university course website and say which of the course's study modules it refers
students to.

The page belongs to $scope of the course. Its title: "$title". This is part $part of $parts of the page.

The modules. These are the only allowed answers; each has a code, its name, and some of its page titles:
$menu

A module counts when this text tells students to study, use or work on it: for example it is listed as a knowledge
module, scheduled in a week or sprint, or named as material for a task or deliverable. It does not count when its
subject only comes up as an ordinary phrase (for example "business understanding" or "deep learning" used as plain
words, not as the name of material to study). When several modules have similar names, pick the one whose name and
page titles fit the text; pick more than one only when the text refers to each of them.

Reply with JSON only, no other text:
{"modules": [{"code": "M07", "quote": "the words in the text that refer to the module, copied exactly, at most 15 words"}]}
If the text refers to none of the modules, reply {"modules": []}.

The text:
<<<
$text
>>>
