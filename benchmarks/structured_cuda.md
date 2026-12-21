# Structured output: smollm2, 30 extraction prompts, greedy, cuda/float32

| | Valid JSON | Matches schema | Name | Age | City | Job | Skills (overlap) | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unconstrained | 57% | 0% | 0% | 0% | 0% | 0% | 0% | 22.2 |
| constrained | 100% | 100% | 100% | 97% | 100% | 100% | 94% | 22.3 |

Examples:

- *unconstrained* - Hyderabad-based chef Ananya Gupta (50) lists react and python as his main skills.
  `{
  "type": "object",
  "properties": {
    "name": {
      "type": "string"
    },
    "age": {
      "type": "integer"
    },
    "city": {
      "type": "string"
    },
    "job": {
      "type": "`
- *constrained* - Hyderabad-based chef Ananya Gupta (50) lists react and python as his main skills.
  `{"name": "Ananya Gupta", "age": 50, "city": "Hyderabad", "job": "Chef", "skills": ["react", "python"]}`
- *unconstrained* - Meet Ananya Khan from Kochi: 25 years old, works as a chef, skilled in public speaking and first aid and cooking.
  `{
  "type": "object",
  "properties": {
    "name": {
      "type": "string"
    },
    "age": {
      "type": "integer"
    },
    "city": {
      "type": "string"
    },
    "job": {
      "type": "`
- *constrained* - Meet Ananya Khan from Kochi: 25 years old, works as a chef, skilled in public speaking and first aid and cooking.
  `{"name": "Ananya Khan", "age": 25, "city": "Kochi", "job": "Chef", "skills": ["Public Speaking", "First Aid", "Cooking"]}`
- *unconstrained* - Lucknow-based teacher Fatima Das (49) lists sql and design as her main skills.
  `{"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}, "job": {"type": "string"}, "skills": {"type": "array", "items": {"type": "string"}`
- *constrained* - Lucknow-based teacher Fatima Das (49) lists sql and design as her main skills.
  `{"name": "Fatima Das", "age": 49, "city": "Lucknow", "job": "teacher", "skills": ["sql", "design"]}`
