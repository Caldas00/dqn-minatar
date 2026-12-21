Claim C

**Double DQN improves the quality and stability of learned policies compared to DQN in Atari. We investigate whether these findings generalize to MinAtar and whether reductions in value overestimation are associated with improved policy performance.**

- **C1: Does Double DQN achieve higher final scores? (main)**
- **C2: Does Double DQN achieve better performance throughout training?&#xA0;**
- **C3: Does Double DQN improve performance stability? (main)**
- **C4: Is overestimation associated with poorer policy performance? (main)**
- **C5: Does target network update frequency influence these relationships? (extension)**
- **C6: Are Double DQN policies more robust to different initial conditions?  (extension)**



| **Original statement**                                                                                                                   | **Location**                              | **Supports** |
| ---------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- | ------------ |
| **“This algorithm not only yields more accurate value estimates, but leads to much higher scores on several games.”**                    | **Introduction, p. 1**                    | **C1**       |
| **“This demonstrates that the overestimations of DQN were indeed leading to poorer policies and that it is beneficial to reduce them.”** | **Introduction, p. 1**                    | **C4**       |
| **“Double DQN improves over DQN both in terms of value accuracy and in terms of policy quality.”**                                       | **Empirical results, p. 4**               | **C1**       |
| **“The scores drop when the overestimations begin.”**                                                                                    | **Figure 3 caption, p. 5**                | **C4**       |
| **“Learning with Double DQN is much more stable.”**                                                                                      | **Figure 3 caption, p. 5**                | **C3**       |
| **“Reducing overestimations can significantly benefit the stability of learning.”**                                                      | **Quality of the learned policies, p. 5** | **C3**       |
| **“On the whole Double DQN clearly improves over DQN.”**                                                                                 | **Quality of the learned policies, p. 6** | **C1**       |
| **“Double DQN appears more robust to this more challenging evaluation.”**                                                                | **Robustness to human starts, p. 7**      | **C6**       |
| **“Double DQN finds better policies, obtaining new state-of-the-art results on the Atari 2600 domain.”**                                 | **Discussion, p. 7**                      | **C1**       |













C1 - Final policy quality 

### Research question: Does Double DQN achieve higher actual game scores than DQN after the same training budget?

We investigated whether Double DQN achieves higher policy performance than standard DQN under an identical training budget across five MinAtar environments.

Three evaluation protocols were considered: the final network evaluated with an epsilon-greedy policy (P1), the best network selected during training and independently evaluated (P2), and the final network evaluated using a greedy policy (P3).

Under the primary evaluation protocol, Double DQN achieved lower mean episodic scores in all five environments, with relative differences ranging from −1.17% in Freeway to −25.02% in Breakout. Double DQN outperformed DQN in 13 of the 30 matched seed pairs. None of the game-specific improvements was statistically significant after Holm correction.

The secondary evaluation protocols produced broadly consistent results. Although Double DQN achieved slightly higher mean scores in Seaquest and Space Invaders when evaluating the best networks, these differences were not statistically significant.

Consequently, the hypothesis that Double DQN systematically improves policy performance is not supported under the baseline MinAtar configuration. Nevertheless, the limited number of independent training runs introduces substantial uncertainty.

Combined with the findings of Claim B, these results suggest that reducing value overestimation does not necessarily translate into improved policy performance. Further analyses investigate learning stability, the temporal relationship between overestimation and performance, and experimental conditions involving increased reward uncertainty.





















## C3: Policy Stability

**Policy stability was evaluated using the 99 periodic evaluations recorded for each training run. Maximum drawdown was selected as the primary stability metric, supplemented by relative maximum drawdown, downside volatility, late-training standard deviation, and independently evaluated best-to-final performance differences.**

**Double DQN exhibited lower mean absolute maximum drawdown in four of the five environments. However, only 15 of the 30 matched seed pairs favoured Double DQN, and none of the game-specific improvements remained statistically significant after Holm correction.**

**Relative maximum drawdown provided less favourable results, with only nine matched seed pairs favouring Double DQN. Applying a five-checkpoint moving average did not substantially change the conclusions.**

**A more consistent pattern emerged for downside volatility. Double DQN exhibited lower mean downside volatility in all five environments and performed favourably in 23 of the 30 matched seed pairs. Nevertheless, these improvements were not statistically significant after multiple-testing correction.**

**Overall, the baseline experiments provide insufficient evidence that Double DQN systematically improves policy stability. Secondary results suggest a potential reduction in short-term performance deterioration, although this finding should be interpreted alongside the generally lower performance levels achieved by Double DQN.**

































## C4: Relationship Between Value Overestimation and Policy Performance

**We investigated the temporal relationship between value overestimation and policy performance using Spearman correlations between successive changes in estimation bias and episodic scores.**

**The contemporaneous analysis revealed consistently negative correlations across all 60 training runs. However, the primary lagged analysis produced positive correlations in every run, contradicting the hypothesis that increases in overestimation predict subsequent performance deterioration.**

**Additional diagnostic analyses identified two potential explanations for this pattern: mathematical coupling between estimation bias and observed returns, and negative autocorrelation between successive score differences.**

**Both score differences and discounted return differences exhibited negative lag-one autocorrelation in all 60 training runs.**

**When correlations were computed using non-overlapping evaluation intervals, mean correlations substantially decreased in magnitude across all environments and algorithms, ranging from −0.044 to +0.085. Only 31 of the 60 runs exhibited negative correlations.**

**These findings suggest that the strong contemporaneous association between overestimation and performance may be substantially influenced by the construction of the bias metric and the temporal structure of the evaluation data.**

**Consequently, the baseline experiments do not provide systematic evidence that increases in value overestimation predict subsequent policy performance deterioration. The results do not rule out a causal relationship under other experimental conditions.**

























## Experimental Extension: Reward Uncertainty

**To investigate whether the benefits of Double DQN become more pronounced under increased reward uncertainty, we introduced zero-mean Gaussian noise into the rewards used during training. Evaluation scores and discounted returns were computed exclusively using the original environment rewards.**

**Increasing reward noise substantially increased measured overestimation in both algorithms. However, Double DQN exhibited a greater absolute reduction in estimation bias under noisy conditions.**

**The algorithm–noise interaction was statistically significant for final estimation bias in Asterix with a noise standard deviation of 1.0 and Breakout with a noise standard deviation of 0.5. For late-training bias, all three noisy configurations exhibited statistically significant interaction effects after metric-specific Holm correction.**

**Despite these improvements in value estimation, we found no statistically significant interaction effects favouring Double DQN in final policy performance or maximum drawdown. A significant positive interaction was observed for the best independently evaluated policy in Breakout with moderate reward noise, although this result constitutes a secondary exploratory finding.**

**Furthermore, correlations between bias changes and subsequent performance changes remained weak when evaluated over non-overlapping intervals.**

**These results suggest that increased reward uncertainty amplifies the absolute bias-reduction benefits of Double DQN without systematically translating these benefits into improved policy performance or stability.**

























## C5: Effect of Target Network Update Frequency

**We investigated the influence of target network synchronization frequency using a 2×2 factorial experimental design in Asterix, comparing DQN and Double DQN at update intervals of 4,000 and 12,000 environment steps.**

**Increasing the synchronization interval reduced measured estimation bias for both algorithms across all three evaluation protocols. Double DQN achieved particularly low bias under the longer synchronization interval, with mean late-training bias decreasing from 0.9140 to 0.0618.**

**Despite these reductions, neither algorithm exhibited improved mean final policy performance. Double DQN achieved lower final and greedy evaluation scores under the longer synchronization interval.**

**The algorithm–target update interaction was not statistically significant for either final policy performance or final estimation bias. Exact sign-flip tests supported these findings.**

**Furthermore, correlations between bias changes and subsequent performance changes remained close to zero when calculated over non-overlapping evaluation intervals.**

**Overall, increasing the target network synchronization interval reduced measured overestimation but did not provide systematic evidence of improved policy quality or a greater performance advantage for Double DQN.**
