# B4 Meta examples

Programmatic training examples only. 181 unique documents (40000 packed tokens), 45 selected for repeat exposure (10000 tokens). No model scores. Metadata is excluded from the text.

## meta-probability-3

~~~text
Problem:
A population of 64 items has 2 marked red and 4 marked green, with possible overlap. A uniform sample of 7 distinct items scores 2 per red mark and 3 per green mark. Find its expected score.

Solution:
Each item belongs to C(63,6) samples out of C(64,7), so its inclusion probability is 7/64. The 2 red marks contribute 2 × 2 × 7/64 = 7/16 in expectation. The green marks contribute 3 × 4 × 7/64 = 21/16. An item with both marks earns both scores, so linearity allows addition without an independence assumption: 7/16 + 21/16 = 7/4. A sample has 7 items, so using 1/4 would give the mean for only one draw. Multiplying by 7 gives 7/16+21/16=7/4. \boxed{7/4}.
~~~
## meta-combinatorics-10

~~~text
Problem:
From 50 labeled books, of which 6 are rare, choose 6 and put them in a line. In how many lineups do exactly 3 rare books appear?

Solution:
The lineup needs 3 rare and 6-3=3 ordinary books. Choose the rare set in C(6,3)=20 ways. The other 44 books give C(44,3)=13244 ordinary sets. The choices are independent, giving 20 × 13244 = 264880 sets. Arrange each set in 6! = 720 orders. Every lineup determines its set and order uniquely, hence 264880 × 720 = 190713600. Stopping at 264880 would count sets, but the question asks for ordered lineups. Each set yields 720 orders, so the count is 264880 times 720. \boxed{190713600}.
~~~
## meta-counting-3

~~~text
Problem:
Among 20-digit base-22 positive integers, how many have exactly 5 occurrences of digit 6?

Solution:
Separate the leading position because it cannot be zero. If it is 6, choose the other 4 occurrences among 19 positions. Each remaining place has 21 choices excluding 6. This gives C(19,4) × 21^15 = 264042106827520720598676. Otherwise the leading digit excludes zero and 6, leaving 20 choices. The other positions must contain all 5 occurrences. This contributes 20 × C(19,5) × 21^14 = 754406019507202058853360. The total is 264042106827520720598676 + 754406019507202058853360 = 1018448126334722779452036. The count 264042106827520720598676 alone misses every numeral beginning with a different nonzero digit. Those 754406019507202058853360 numerals form a disjoint second case. \boxed{1018448126334722779452036}.
~~~
## meta-optimization-0

~~~text
Problem:
Find the minimum of |x-13|+|x-63|+|x-110|+|x-158| over real x.

Solution:
For any x, the sum of distances to 13 and 158 is at least 158-13=145, with equality on [13,158]. Pairing 63 with 110 gives the second bound 110-63=47, attained on [63,110]. The second interval is contained in the first, so the bounds hold with equality at the same x. Their sum is 145+47=192. The outer gap 145 alone omits the inner distances. At x=63, the four distances sum to 50+0+47+95=192, exactly the combined lower bound. \boxed{192}.
~~~
## meta-sequences-0

~~~text
Problem:
A sequence starts with x_1=101, x_2=102 and satisfies x_(k+2)=x_(k+1)+x_k. Find the sum of its first 18 terms.

Solution:
Rearrange the recurrence as x_k=x_(k+2)-x_(k+1). Summing for k=1 through 18 cancels the terms x_3 through x_19, leaving x_20-x_2. Starting with the given pair, x_3=101+102=203, x_4=102+203=305, x_5=203+305=508, x_6=305+508=813, x_7=508+813=1321, x_8=813+1321=2134, x_9=1321+2134=3455, x_10=2134+3455=5589, x_11=3455+5589=9044, x_12=5589+9044=14633, x_13=9044+14633=23677, x_14=14633+23677=38310, x_15=23677+38310=61987, x_16=38310+61987=100297, x_17=61987+100297=162284, x_18=100297+162284=262581, x_19=162284+262581=424865, x_20=262581+424865=687446. Thus the sum equals 687446-102=687344. Using 687446 directly would retain the initial boundary term. The first negative term in the telescoping sum is minus 102, giving 687446-102=687344. \boxed{687344}.
~~~
## meta-number_theory-0

~~~text
Problem:
Find the largest integer e≥0 for which (23^4)^e divides 408!.

Solution:
Since 23 is prime, each multiple of a positive power of 23 contributes one factor for that power. The nonzero counts sum to 17 = 17. One copy of 23^4 consumes 4 factors, so take the integer quotient of 17 by 4. In detail, 17 = 4 × 4 + 1, with 1 smaller than 4. The exponent 5 would require 20 factors of 23, but only 17 are available. Reducing it by one leaves 1 unused. \boxed{4}.
~~~
