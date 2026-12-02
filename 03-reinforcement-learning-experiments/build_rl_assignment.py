import os
import sys
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# Page dimensions (A4 at 150 DPI)
W, H = 1240, 1754
BG_COLOR = (252, 251, 248) # Warm paper white
INK_COLOR = (22, 38, 68)    # Ballpoint dark blue ink
HEADER_COLOR = (18, 32, 58) # Slightly darker for headings
ACCENT_INK = (195, 35, 35)  # Red pen for marks / highlights if needed

# Fonts
font_path = r'C:\Windows\Fonts\Inkfree.ttf'
if not os.path.exists(font_path):
    font_path = r'C:\Windows\Fonts\segoepr.ttf'

font_title = ImageFont.truetype(font_path, 34)
font_q = ImageFont.truetype(font_path, 30)
font_sub = ImageFont.truetype(font_path, 28)
font_body = ImageFont.truetype(font_path, 25)
font_formula = ImageFont.truetype(font_path, 26)
font_sm = ImageFont.truetype(font_path, 22)

def create_page():
    im = Image.new('RGB', (W, H), color=BG_COLOR)
    draw = ImageDraw.Draw(im)
    return im, draw

def draw_header_bar(draw, page_num):
    # Top corner USN and page number
    draw.text((80, 45), "Ayush Yadav | USN: 24BTLCL003", fill=(100, 110, 125), font=font_sm)
    draw.text((W - 180, 45), f"Page {page_num}", fill=(100, 110, 125), font=font_sm)
    draw.line([(80, 75), (W - 80, 75)], fill=(225, 220, 210), width=1)

def draw_table(draw, x, y, headers, rows, col_widths, row_height=42):
    total_w = sum(col_widths)
    cur_y = y
    
    # Draw header
    cur_x = x
    for i, h in enumerate(headers):
        draw.rectangle([cur_x, cur_y, cur_x + col_widths[i], cur_y + row_height], outline=INK_COLOR, width=2)
        draw.text((cur_x + 8, cur_y + 8), h, fill=HEADER_COLOR, font=font_sub)
        cur_x += col_widths[i]
    cur_y += row_height
    
    # Draw rows
    for r in rows:
        cur_x = x
        for i, val in enumerate(r):
            draw.rectangle([cur_x, cur_y, cur_x + col_widths[i], cur_y + row_height], outline=INK_COLOR, width=1)
            # Text wrapping if too long
            draw.text((cur_x + 8, cur_y + 9), val, fill=INK_COLOR, font=font_sm)
            cur_x += col_widths[i]
        cur_y += row_height
    return cur_y + 15

# ==============================================================================
# PAGE 2: Continuation of Q1 + Q2 (Policies)
# ==============================================================================
im2, d2 = create_page()
draw_header_bar(d2, 2)
y = 100

d2.text((80, y), "Real-life Example - Self-driving Car:", fill=HEADER_COLOR, font=font_sub); y += 45
items_q1 = [
    ("• State:", "Current position, speed, and real-time traffic conditions."),
    ("• Action:", "Turn left, turn right, accelerate, or apply brakes."),
    ("• Transition:", "Probability of reaching next state after taking an action."),
    ("• Reward:", "Positive reward for safe travel; negative penalty for collisions."),
    ("• Discount Factor:", "Balances immediate traffic moves with long-term safety.")
]
for label, desc in items_q1:
    d2.text((100, y), label, fill=HEADER_COLOR, font=font_body)
    d2.text((310, y), desc, fill=INK_COLOR, font=font_body)
    y += 38

y += 8
d2.text((80, y), "Conclusion: MDP provides the rigorous mathematical framework for an agent", fill=INK_COLOR, font=font_body); y += 34
d2.text((80, y), "to discover optimal decision-making policies under uncertain dynamics.", fill=INK_COLOR, font=font_body); y += 55

# Question 2
d2.line([(80, y), (W - 80, y)], fill=(215, 210, 200), width=1); y += 15
d2.text((80, y), "Q2. What is a policy in Reinforcement Learning? Differentiate between", fill=HEADER_COLOR, font=font_q); y += 40
d2.text((80, y), "deterministic and stochastic policies with examples. [5 Marks]", fill=HEADER_COLOR, font=font_q); y += 50

d2.text((80, y), "Definition:", fill=HEADER_COLOR, font=font_sub); y += 38
d2.text((80, y), "A policy (π) is the core strategy or mapping followed by an agent to determine", fill=INK_COLOR, font=font_body); y += 34
d2.text((80, y), "which action to select when occupying a specific environmental state. It fully", fill=INK_COLOR, font=font_body); y += 34
d2.text((80, y), "governs the behavioral dynamics of the learning agent.", fill=INK_COLOR, font=font_body); y += 48

d2.text((80, y), "1. Deterministic Policy:", fill=HEADER_COLOR, font=font_sub); y += 38
d2.text((100, y), "- Selects a fixed, unique action for each state without any randomness.", fill=INK_COLOR, font=font_body); y += 34
d2.text((100, y), "- Mathematical Representation:    π(s) = a", fill=HEADER_COLOR, font=font_formula); y += 36
d2.text((100, y), "- Example: A warehouse robot always turns RIGHT upon reaching junction J1.", fill=INK_COLOR, font=font_body); y += 48

d2.text((80, y), "2. Stochastic Policy:", fill=HEADER_COLOR, font=font_sub); y += 38
d2.text((100, y), "- Outputs a probability distribution over the set of all available actions.", fill=INK_COLOR, font=font_body); y += 34
d2.text((100, y), "- Mathematical Representation:    π(a | s) = P(A_t = a | S_t = s)", fill=HEADER_COLOR, font=font_formula); y += 36
d2.text((100, y), "- Example: In poker or exploration, robot picks Move Left with 70% probability", fill=INK_COLOR, font=font_body); y += 34
d2.text((120, y), "and Move Right with 30% probability to maintain active exploration.", fill=INK_COLOR, font=font_body); y += 48

# Table of differences
d2.text((80, y), "Comparison Between Deterministic and Stochastic Policies:", fill=HEADER_COLOR, font=font_sub); y += 40
h_diff = ["Feature", "Deterministic Policy π(s)", "Stochastic Policy π(a|s)"]
rows_diff = [
    ["Action Selection", "Always maps to a single fixed action", "Outputs a probability distribution over actions"],
    ["Randomness", "Zero randomness; strictly deterministic", "Involves probabilistic sampling (randomness)"],
    ["Formula", "π(s) = a", "π(a | s) = P(A_t = a | S_t = s)"],
    ["Predictability", "100% repeatable and predictable", "Behavior varies across multiple episodes"],
    ["Primary Use", "Optimal for deterministic, fully known tasks", "Crucial for exploration (Bandits, Policy Gradients)"]
]
y = draw_table(d2, 80, y, h_diff, rows_diff, [220, 420, 440], row_height=38)

d2.text((80, y), "Conclusion: Deterministic policies provide predictable actions in known states,", fill=INK_COLOR, font=font_body); y += 34
d2.text((80, y), "whereas stochastic policies are essential for exploration in uncertain environments.", fill=INK_COLOR, font=font_body)

im2_path = r"d:\mangoDB and no sql\page2_handwritten.png"
im2.save(im2_path)
print("Rendered Page 2!")

# ==============================================================================
# PAGE 3: Q3 Value Functions (V and Q)
# ==============================================================================
im3, d3 = create_page()
draw_header_bar(d3, 3)
y = 100

d3.text((80, y), "Q3. Explain the state-value function and action-value function. Write their", fill=HEADER_COLOR, font=font_q); y += 40
d3.text((80, y), "mathematical representations and explain their importance. [5 Marks]", fill=HEADER_COLOR, font=font_q); y += 50

d3.text((80, y), "In Reinforcement Learning, value functions quantify the long-term desirability", fill=INK_COLOR, font=font_body); y += 34
d3.text((80, y), "of states or state-action pairs by evaluating the expected cumulative future reward.", fill=INK_COLOR, font=font_body); y += 48

d3.text((80, y), "1. State-Value Function: V^π(s)", fill=HEADER_COLOR, font=font_sub); y += 38
d3.text((100, y), "- Measures the expected return starting from state s and following policy π thereafter.", fill=INK_COLOR, font=font_body); y += 34
d3.text((100, y), "- Mathematical Representation:", fill=HEADER_COLOR, font=font_body); y += 36

# Formula Box
d3.rectangle([120, y, 980, y + 55], outline=HEADER_COLOR, width=2, fill=(245, 243, 238))
d3.text((140, y + 10), "V^π(s) = E_π [ Σ_{t=0}^∞  γ^t · R_{t+1}  |  S_0 = s ]", fill=HEADER_COLOR, font=font_title)
y += 75

d3.text((100, y), "Where:", fill=HEADER_COLOR, font=font_body); y += 32
d3.text((120, y), "• V^π(s)  = Value of state s under policy π", fill=INK_COLOR, font=font_sm); y += 28
d3.text((120, y), "• γ ∈ [0, 1] = Discount factor (models temporal importance of future gains)", fill=INK_COLOR, font=font_sm); y += 28
d3.text((120, y), "• R_{t+1}   = Immediate reward received at transition step t+1", fill=INK_COLOR, font=font_sm); y += 28
d3.text((120, y), "• E_π [ · ] = Mathematical expectation over environment trajectories under π", fill=INK_COLOR, font=font_sm); y += 34
d3.text((100, y), "Example: In chess, a board position where your queen controls the center has a", fill=INK_COLOR, font=font_body); y += 34
d3.text((100, y), "significantly higher state-value V(s) than an exposed king position.", fill=INK_COLOR, font=font_body); y += 50

d3.text((80, y), "2. Action-Value Function: Q^π(s, a)", fill=HEADER_COLOR, font=font_sub); y += 38
d3.text((100, y), "- Measures expected return starting from state s, taking arbitrary action a,", fill=INK_COLOR, font=font_body); y += 34
d3.text((120, y), "and thereafter adhering strictly to policy π.", fill=INK_COLOR, font=font_body); y += 36
d3.text((100, y), "- Mathematical Representation:", fill=HEADER_COLOR, font=font_body); y += 36

# Formula Box
d3.rectangle([120, y, 1040, y + 55], outline=HEADER_COLOR, width=2, fill=(245, 243, 238))
d3.text((140, y + 10), "Q^π(s, a) = E_π [ Σ_{t=0}^∞  γ^t · R_{t+1}  |  S_0 = s, A_0 = a ]", fill=HEADER_COLOR, font=font_title)
y += 75

d3.text((100, y), "Where Q^π(s, a) evaluates the quality of choosing action a explicitly in state s.", fill=INK_COLOR, font=font_body); y += 34
d3.text((100, y), "Example: At an intersection, taking action 'Brake' yields a high positive Q-value", fill=INK_COLOR, font=font_body); y += 34
d3.text((100, y), "when the light turns red, while 'Accelerate' produces a heavy negative Q-value.", fill=INK_COLOR, font=font_body); y += 50

d3.text((80, y), "Importance of Value Functions in Reinforcement Learning:", fill=HEADER_COLOR, font=font_sub); y += 38
imp_points = [
    "1. Policy Evaluation: Quantifies how well the agent's current policy performs.",
    "2. Policy Improvement: Enables greedy action selection: π'(s) = argmax_a Q(s, a).",
    "3. Overcomes Delayed Rewards: Backpropagates future wins/penalties to current steps.",
    "4. Foundation of Modern Algorithms: Essential for Q-Learning, SARSA, and Actor-Critic.",
    "5. Prevents Greedy Myopia: Ensures decisions maximize long-term lifetime return."
]
for p in imp_points:
    d3.text((100, y), p, fill=INK_COLOR, font=font_body); y += 36

y += 10
d3.text((80, y), "Conclusion: V(s) evaluates states, whereas Q(s, a) evaluates state-action pairs,", fill=INK_COLOR, font=font_body); y += 34
d3.text((80, y), "providing the necessary gradient to guide optimal policy search.", fill=INK_COLOR, font=font_body)

im3_path = r"d:\mangoDB and no sql\page3_handwritten.png"
im3.save(im3_path)
print("Rendered Page 3!")

# ==============================================================================
# PAGE 4: Q4 Bellman Equations
# ==============================================================================
im4, d4 = create_page()
draw_header_bar(d4, 4)
y = 100

d4.text((80, y), "Q4. What are Bellman Equations? Explain the Bellman Expectation Equation", fill=HEADER_COLOR, font=font_q); y += 40
d4.text((80, y), "and Bellman Optimality Equation. [5 Marks]", fill=HEADER_COLOR, font=font_q); y += 50

d4.text((80, y), "Definition:", fill=HEADER_COLOR, font=font_sub); y += 38
d4.text((80, y), "Bellman Equations decompose the value function into two recursive terms: the", fill=INK_COLOR, font=font_body); y += 34
d4.text((80, y), "immediate reward received from the current step, plus the discounted expected", fill=INK_COLOR, font=font_body); y += 34
d4.text((80, y), "value of all subsequent successor states. They establish: Value = Immediate + γ·Future.", fill=INK_COLOR, font=font_body); y += 48

d4.text((80, y), "1. Bellman Expectation Equation:", fill=HEADER_COLOR, font=font_sub); y += 38
d4.text((100, y), "- Recursively expresses state-value V^π(s) under a designated policy π:", fill=INK_COLOR, font=font_body); y += 36

# Formula Box
d4.rectangle([100, y, 1080, y + 60], outline=HEADER_COLOR, width=2, fill=(245, 243, 238))
d4.text((120, y + 12), "V^π(s) = Σ_a π(a|s)  Σ_{s', r}  p(s', r | s, a) [ r + γ · V^π(s') ]", fill=HEADER_COLOR, font=font_title)
y += 80

d4.text((100, y), "- For Action-Value Q^π(s, a):", fill=INK_COLOR, font=font_body); y += 34
d4.rectangle([100, y, 1100, y + 60], outline=HEADER_COLOR, width=2, fill=(245, 243, 238))
d4.text((120, y + 12), "Q^π(s, a) = Σ_{s', r} p(s', r | s, a) [ r + γ · Σ_{a'} π(a'|s') Q^π(s', a') ]", fill=HEADER_COLOR, font=font_title)
y += 80

d4.text((100, y), "Explanation: Averages across all stochastic choices weighted by π(a|s) and transition", fill=INK_COLOR, font=font_body); y += 34
d4.text((100, y), "probabilities p(s', r | s, a). Used directly in Policy Evaluation.", fill=INK_COLOR, font=font_body); y += 48

d4.text((80, y), "2. Bellman Optimality Equation:", fill=HEADER_COLOR, font=font_sub); y += 38
d4.text((100, y), "- Defines the value function under the theoretical OPTIMAL policy π*.", fill=INK_COLOR, font=font_body); y += 34
d4.text((100, y), "- Replaces policy averaging with the MAX operator over all candidate actions:", fill=INK_COLOR, font=font_body); y += 36

# Formula Box
d4.rectangle([100, y, 1080, y + 60], outline=HEADER_COLOR, width=2, fill=(245, 243, 238))
d4.text((120, y + 12), "V*(s) = max_a  Σ_{s', r}  p(s', r | s, a) [ r + γ · V*(s') ]", fill=HEADER_COLOR, font=font_title)
y += 80

d4.text((100, y), "- Similarly for Optimal Q-value Q*(s, a):", fill=INK_COLOR, font=font_body); y += 34
d4.rectangle([100, y, 1080, y + 60], outline=HEADER_COLOR, width=2, fill=(245, 243, 238))
d4.text((120, y + 12), "Q*(s, a) = Σ_{s', r} p(s', r | s, a) [ r + γ · max_{a'} Q*(s', a') ]", fill=HEADER_COLOR, font=font_title)
y += 80

d4.text((100, y), "Explanation: Since the optimal agent always selects the action with greatest", fill=INK_COLOR, font=font_body); y += 34
d4.text((100, y), "expected return, the equation enforces non-linear max constraints.", fill=INK_COLOR, font=font_body); y += 48

# Table of differences
d4.text((80, y), "Key Differences Between Expectation and Optimality Equations:", fill=HEADER_COLOR, font=font_sub); y += 38
h_bel = ["Aspect", "Bellman Expectation Equation", "Bellman Optimality Equation"]
rows_bel = [
    ["Goal", "Evaluates a given, fixed policy π", "Finds the theoretical optimal policy π*"],
    ["Action Selection", "Weighted average by policy π(a|s)", "Greedy maximum operator (max_a)"],
    ["Mathematical Nature", "Linear system of equations (solve via matrix inv)", "Non-linear system (requires iterative DP / RL)"],
    ["Usage", "Policy Evaluation step in Policy Iteration", "Value Iteration and Q-Learning convergence"]
]
y = draw_table(d4, 80, y, h_bel, rows_bel, [220, 420, 440], row_height=38)

d4.text((80, y), "Conclusion: Bellman Equations turn intractable infinite-horizon problems into", fill=INK_COLOR, font=font_body); y += 34
d4.text((80, y), "tractable, recursive single-step dynamic programming updates.", fill=INK_COLOR, font=font_body)

im4_path = r"d:\mangoDB and no sql\page4_handwritten.png"
im4.save(im4_path)
print("Rendered Page 4!")

# ==============================================================================
# PAGE 5: Q5 Model-Based vs Model-Free & Algorithms
# ==============================================================================
im5, d5 = create_page()
draw_header_bar(d5, 5)
y = 100

d5.text((80, y), "Q5. Differentiate between model-based and model-free Reinforcement", fill=HEADER_COLOR, font=font_q); y += 40
d5.text((80, y), "Learning. Explain Dynamic Programming and Q-Learning. [5 Marks]", fill=HEADER_COLOR, font=font_q); y += 50

d5.text((80, y), "1. Model-Based Reinforcement Learning:", fill=HEADER_COLOR, font=font_sub); y += 38
d5.text((100, y), "- Relies on an explicit transition model P(s'|s,a) and reward model R(s,a).", fill=INK_COLOR, font=font_body); y += 34
d5.text((100, y), "- The agent simulates hypothetical futures before committing physical actions.", fill=INK_COLOR, font=font_body); y += 34
d5.text((100, y), "- Example: Chess engines (Stockfish) searching lookahead trees before moving.", fill=INK_COLOR, font=font_body); y += 46

d5.text((80, y), "2. Model-Free Reinforcement Learning:", fill=HEADER_COLOR, font=font_sub); y += 38
d5.text((100, y), "- Operates without knowing environmental transition probabilities or dynamics.", fill=INK_COLOR, font=font_body); y += 34
d5.text((100, y), "- The agent samples direct experience tuples (s, a, r, s') through trial-and-error.", fill=INK_COLOR, font=font_body); y += 34
d5.text((100, y), "- Example: An autonomous car learning lane centering by reacting to sensor data.", fill=INK_COLOR, font=font_body); y += 46

# Comparison table
d5.text((80, y), "Comparison Between Model-Based and Model-Free Approaches:", fill=HEADER_COLOR, font=font_sub); y += 38
h_mf = ["Feature", "Model-Based RL", "Model-Free RL"]
rows_mf = [
    ["Environment Model", "Explicitly known or learned (P and R)", "Completely unknown; no model required"],
    ["Learning Strategy", "Planning and virtual simulation", "Direct trial-and-error interaction"],
    ["Sample Efficiency", "High (fewer physical samples needed)", "Lower (requires extensive environment trials)"],
    ["Computational Focus", "Heavy planning search at inference", "Fast inference; heavy experience sampling"],
    ["Canonical Example", "Dynamic Programming (Policy/Value Iteration)", "Q-Learning, SARSA, Policy Gradients"]
]
y = draw_table(d5, 80, y, h_mf, rows_mf, [220, 420, 440], row_height=38)

d5.text((80, y), "Solution Techniques:", fill=HEADER_COLOR, font=font_sub); y += 38

d5.text((80, y), "A. Dynamic Programming (DP):", fill=HEADER_COLOR, font=font_body); y += 34
d5.text((100, y), "• Model-based approach requiring complete knowledge of transition matrices.", fill=INK_COLOR, font=font_sm); y += 28
d5.text((100, y), "• Solves MDPs by recursively bootstrapping Bellman equations across all states.", fill=INK_COLOR, font=font_sm); y += 28
d5.text((100, y), "• Core algorithms: Policy Iteration (exact evaluation + improvement) and Value Iteration.", fill=INK_COLOR, font=font_sm); y += 40

d5.text((80, y), "B. Q-Learning Algorithm:", fill=HEADER_COLOR, font=font_body); y += 34
d5.text((100, y), "• Model-free, off-policy Temporal Difference (TD) control algorithm.", fill=INK_COLOR, font=font_sm); y += 28
d5.text((100, y), "• Learns optimal action values Q*(s, a) directly without environment dynamics.", fill=INK_COLOR, font=font_sm); y += 32

# Q-Learning Formula Box
d5.rectangle([100, y, 1080, y + 60], outline=HEADER_COLOR, width=2, fill=(245, 243, 238))
d5.text((120, y + 12), "Q(s, a) ← Q(s, a) + α [ r + γ · max_{a'} Q(s', a')  -  Q(s, a) ]", fill=HEADER_COLOR, font=font_title)
y += 78

d5.text((100, y), "Where:", fill=HEADER_COLOR, font=font_sm); y += 28
d5.text((120, y), "• α ∈ (0, 1]  = Learning rate (weight given to new information)", fill=INK_COLOR, font=font_sm); y += 26
d5.text((120, y), "• r + γ max Q(s', a') = TD Target (estimated total return)", fill=INK_COLOR, font=font_sm); y += 26
d5.text((120, y), "• [TD Target - Q(s, a)] = TD Error (discrepancy between estimate and reality)", fill=INK_COLOR, font=font_sm); y += 38

d5.text((80, y), "Conclusion: Dynamic Programming computes policies offline using complete models,", fill=INK_COLOR, font=font_body); y += 34
d5.text((80, y), "whereas Q-Learning adapts dynamically through real-world experience.", fill=INK_COLOR, font=font_body)

im5_path = r"d:\mangoDB and no sql\page5_handwritten.png"
im5.save(im5_path)
print("Rendered Page 5!")

# ==============================================================================
# PAGE 6: Quick Revision - Formulas & Student Verification
# ==============================================================================
im6, d6 = create_page()
draw_header_bar(d6, 6)
y = 100

d6.text((80, y), "Quick Revision - Key Mathematical Formulations:", fill=HEADER_COLOR, font=font_title); y += 55

h_rev = ["Concept / Topic", "Mathematical Formula / Notation", "Interpretation"]
rows_rev = [
    ["Deterministic Policy", "π(s) = a", "Maps state deterministically to one action"],
    ["Stochastic Policy", "π(a | s) = P(A_t = a | S_t = s)", "Outputs probability distribution over actions"],
    ["State-Value Function", "V^π(s) = E_π [ Σ γ^t R_{t+1} | S_0=s ]", "Expected cumulative future reward from state s"],
    ["Action-Value Function", "Q^π(s, a) = E_π [ Σ γ^t R_{t+1} | S_0=s, A_0=a ]", "Expected return taking action a from state s"],
    ["Bellman Expectation", "V^π(s) = Σ π(a|s) Σ p(s',r|s,a) [r + γ V^π(s')]", "Recursive evaluation of fixed policy π"],
    ["Bellman Optimality", "V*(s) = max_a Σ p(s',r|s,a) [r + γ V*(s')]", "Enforces greedy optimal action choice"],
    ["Q-Learning Update", "Q(s,a) ← Q(s,a) + α [r + γ max Q(s',a') - Q(s,a)]", "Model-free TD off-policy value update"]
]
y = draw_table(d6, 80, y, h_rev, rows_rev, [260, 480, 340], row_height=42)

y += 25
d6.text((80, y), "Summary of Conceptual Synthesis:", fill=HEADER_COLOR, font=font_sub); y += 40
summary_bullets = [
    "1. Reinforcement Learning solves sequential decision-making under uncertainty via MDPs.",
    "2. Policies define behaviour: deterministic policies execute fixed rules, stochastic allow exploration.",
    "3. Value functions V(s) and Q(s, a) quantify long-term returns, overcoming immediate reward myopia.",
    "4. Bellman equations provide the fundamental dynamic programming recursion: Value = Immediate + γ·Future.",
    "5. Model-Based RL (DP) plans with known transitions; Model-Free RL (Q-Learning) learns by trial-and-error."
]
for sb in summary_bullets:
    d6.text((100, y), sb, fill=INK_COLOR, font=font_body); y += 38

y += 40
# Verification Box
d6.rectangle([80, y, W - 80, y + 160], outline=HEADER_COLOR, width=2, fill=(245, 243, 238))
d6.text((110, y + 20), "ASSIGNMENT SUBMISSION DETAILS:", fill=HEADER_COLOR, font=font_sub)
d6.text((110, y + 60), "Candidate Name: Ayush Yadav", fill=INK_COLOR, font=font_body)
d6.text((110, y + 95), "University Seat Number: 24BTLCL003", fill=INK_COLOR, font=font_body)
d6.text((110, y + 130), "Course: Reinforcement Learning | Class: AIML - B", fill=INK_COLOR, font=font_body)
d6.text((W - 400, y + 130), "Date: November 2026", fill=INK_COLOR, font=font_body)

im6_path = r"d:\mangoDB and no sql\page6_handwritten.png"
im6.save(im6_path)
print("Rendered Page 6!")

# ==============================================================================
# COMBINE USER'S ORIGINAL PAGE 1 PHOTO + GENERATED HANDWRITTEN PAGES INTO PDF
# ==============================================================================
print("Combining Page 1 Photo + Pages 2-6 into unified PDF...")
p1_photo_path = r"C:/Users/AYUSH YADAV/.gemini/antigravity/brain/7681611c-aa82-48d4-9cf3-85926f5db335/.user_uploaded/media_1795371567075_9e1ccb9f.jpg"
im1_raw = Image.open(p1_photo_path).convert('RGB')

# Resize Page 1 to standard page dimensions (W, H)
im1_canvas = Image.new('RGB', (W, H), color=BG_COLOR)
# Maintain aspect ratio
im1_raw.thumbnail((W - 60, H - 60), Image.Resampling.LANCZOS)
offset_x = (W - im1_raw.width) // 2
offset_y = (H - im1_raw.height) // 2
im1_canvas.paste(im1_raw, (offset_x, offset_y))

pdf_pages = [im1_canvas, im2, im3, im4, im5, im6]

# Save combined PDF
pdf_output_path = r"d:\mangoDB and no sql\24BTLCL003_Ayush_Yadav_RL_Assignment.pdf"
pdf_pages[0].save(
    pdf_output_path,
    save_all=True,
    append_images=pdf_pages[1:],
    resolution=150.0
)
print(f"Generated unified PDF at: {pdf_output_path}")

# Also copy to Documents and Desktop
import shutil
shutil.copy2(pdf_output_path, r"C:\Users\AYUSH YADAV\Documents\24BTLCL003_Ayush_Yadav_RL_Assignment.pdf")
shutil.copy2(pdf_output_path, r"C:\Users\AYUSH YADAV\Desktop\24BTLCL003_Ayush_Yadav_RL_Assignment.pdf")
print("Copied PDF to Documents and Desktop!")
