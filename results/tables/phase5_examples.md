# Phase 5 example cases (test questions)

Made by `scripts/make_phase5_figures.py`. conf = the gate's confidence (0-1).

## GSM8K

Saved by the gate (CRITIC broke it, the gate kept it right): 5 questions. Good fixes blocked (right answer proposed, refused, question ended wrong): 9.

- **Saved** `gsm8k_1302`: gold 72.0; CRITIC's answers by round [72.0, 72.0, 144.0, 144.0, 144.0]; with the gate [72.0, 72.0, 72.0, 72.0, 72.0].
  Question: Matthew has a collection of 12 unique toy soldiers. He wants to sell them for a fair price. He found a buyer who is willing to pay for half his collection $5 per toy, and for the other half $7 per toy
- **Saved** `gsm8k_605`: gold 42.0; CRITIC's answers by round [42.0, 48.0, 48.0, 48.0, 48.0]; with the gate [42.0, 42.0, 42.0, 42.0, 42.0].
  Question: For four hours, Patrick sold 15 cups of lemonade per hour at a price of $0.50 per cup.  In the next two hours, he sold 10 cups of lemonade per hour at a price of $0.60 per cup.  How much money did Pat
- **Saved** `gsm8k_628`: gold 4.0; CRITIC's answers by round [0.0, -1.0, -1.0, -1.0, -1.0]; with the gate [0.0, 0.0, 0.0, 0.0, 0.0].
  Question: Adam really wants to ride the biggest roller coaster at the park. You have to be 4 feet tall to ride it. Adam’s height is 40 inches and he grows 2 inches a year. How many years until he is tall enough
- **Blocked fix** `gsm8k_1020`: gold 22.0; proposed 22.0 in round 2 with conf 0.633 vs kept 0.667 (needed +0.1); final answers [12.0, 12.0, 12.0, 12.0, 12.0].
  Question: John picks 4 bananas on Wednesday. Then he picks 6 bananas on Thursday. On Friday, he picks triple the number of bananas he did on Wednesday. How many bananas does John have?
- **Blocked fix** `gsm8k_934`: gold 410.0; proposed 410.0 in round 4 with conf 0.681 vs kept 0.701 (needed +0.1); final answers [820.0, 820.0, 820.0, 820.0, 820.0].
  Question: Zoey and Sydney are having a watermelon seed spitting contest. Whoever spits their seeds the most total distance wins. They each get one watermelon. Zoey's has 40 seeds and she spits each one 10 feet.
- **Blocked fix** `gsm8k_458`: gold 35.0; proposed 35.0 in round 1 with conf 0.658 vs kept 0.604 (needed +0.1); final answers [0.36842, 0.36842, 0.36842, 0.36842, 0.36842].
  Question: Jennifer's dog has 8 puppies, 3 of which have spots. Brandon's dog has 12 puppies, 4 of which have spots. What percentage of all the puppies have spots?

## SVAMP

Saved by the gate (CRITIC broke it, the gate kept it right): 10 questions. Good fixes blocked (right answer proposed, refused, question ended wrong): 2.

- **Saved** `svamp_989`: gold 3.0; CRITIC's answers by round [3.0, -16.0, -16.0, 4.0, 4.0]; with the gate [3.0, 3.0, 3.0, 3.0, 3.0].
  Question: Rachel had to complete 4 pages of reading homework, 7 pages of math homework and 19 more pages of biology homework. How many more pages of math homework than reading homework did she have?
- **Saved** `svamp_230`: gold 16.0; CRITIC's answers by round [16.0, 16.0, 2.0, 2.0, 2.0]; with the gate [16.0, 16.0, 16.0, 16.0, 16.0].
  Question: Danny collects bottle caps and wrappers. He found 30 bottle caps and 14 wrappers at the park. Now he has 7 bottle caps and 86 wrappers in his collection. How many more bottle caps than wrappers did da
- **Saved** `svamp_853`: gold 96.0; CRITIC's answers by round [96.0, 4.0, 96.0, 96.0, 117.0]; with the gate [96.0, 96.0, 96.0, 96.0, 96.0].
  Question: Faye was placing her pencils and crayons into 16 rows with 6 crayons and 21 pencils in each row. How many crayons does she have?
- **Blocked fix** `svamp_549`: gold 10.0; proposed 10.0 in round 4 with conf 0.634 vs kept 0.627 (needed +0.1); final answers [54.0, 54.0, 54.0, 54.0, 54.0].
  Question: Tiffany was collecting cans for recycling. On monday she had 3 bags of cans. The next day she found 7 more bags of cans and 44 bags of bottles. How many bags of cans did she have altogether?
- **Blocked fix** `svamp_709`: gold 45.0; proposed 45.0 in round 2 with conf 0.707 vs kept 0.723 (needed +0.1); final answers [90.0, 90.0, 90.0, 90.0, 90.0].
  Question: We ordered 9 pizzas. Each pizza has 10 slices. If there are 2 of us How many slices of pizza does each of us get if distributed equally?

## TabMWP

Saved by the gate (CRITIC broke it, the gate kept it right): 16 questions. Good fixes blocked (right answer proposed, refused, question ended wrong): 25.

- **Saved** `tabmwp_8658`: gold 32.0; CRITIC's answers by round [32.0, 64.0, None, None, None]; with the gate [32.0, 32.0, 32.0, 32.0, 32.0].
  Question: Some friends played miniature golf and wrote down their scores. What is the median of the numbers?
- **Saved** `tabmwp_13497`: gold 9.0; CRITIC's answers by round [9.0, 9.0, 6.0, -1.0, None]; with the gate [9.0, 9.0, 9.0, 9.0, 9.0].
  Question: Stefan measured the length of each scarf in the clothing store where he works. How many scarves are at least 60 centimeters but less than 80 centimeters?
- **Saved** `tabmwp_4624`: gold 3.0; CRITIC's answers by round [3.0, 6.0, None, 24.0, 24.0]; with the gate [3.0, 3.0, 3.0, 3.0, 3.0].
  Question: The players on a quiz show received the following scores. What is the median of the numbers?
- **Blocked fix** `tabmwp_14977`: gold 17.0; proposed 17.0 in round 2 with conf 0.708 vs kept 0.678 (needed +0.1); final answers [7.0, 7.0, 7.0, 7.0, 7.0].
  Question: How much would it cost to buy 3 pounds of gummy bears, 3 pounds of yogurt-covered peanuts, and 2 pounds of licorice?
- **Blocked fix** `tabmwp_15127`: gold 8.0; proposed 8.0 in round 4 with conf 0.731 vs kept 0.665 (needed +0.1); final answers [7.8, 7.8, 7.8, 7.8, 7.8].
  Question: Dylan's classmates revealed how many science articles they read. What is the mean of the numbers?
- **Blocked fix** `tabmwp_31251`: gold 6.59; proposed 6.59 in round 1 with conf 0.648 vs kept 0.648 (needed +0.1); final answers ['less than $3.50', 'less than $3.50', 'less than $3.50', 'less than $3.50', 'less than $3.50'].
  Question: If Luther buys 1 pound of raspberry yogurt and 1 pound of low-fat yogurt, how much will he spend?
