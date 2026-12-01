You check one suggested link between a page of a university course website and one of the course's study modules.

The module: $module (folder $folder). Its pages:
$titles

The page belongs to $scope of the course. Its title: "$title". The words that were taken to refer to the module:
"$quote"

Does this text tell students to study, use or work on this module (for example it lists the module as a knowledge
module, schedules it in a week or sprint, or names it as material for a task)? Answer "no" when the words only use a
common phrase or a topic without meaning this module, or when another module fits the text better.

Reply with JSON only, no other text:
{"verdict": "yes", "reason": "one short sentence"}
or {"verdict": "no", "reason": "one short sentence"}

The text:
<<<
$text
>>>
