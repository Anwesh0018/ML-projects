import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# fetching the data
df = pd.read_csv('Students_data.csv')

# df = pd.DataFrame(data)

# Step 2: Normalize the Score column using (x - min) / (max - min)
min_score = df['Score'].min()
max_score = df['Score'].max()

# df['Normalized'] = (df['Score'] - min_score) / (max_score - min_score)

# Step 3: Assign grades based on normalized score
def assign_grade(norm):
    if norm >= 0.9:
        return 'A+'
    elif norm >= 0.75:
        return 'A'
    elif norm >= 0.6:
        return 'B'
    elif norm >= 0.4:
        return 'C'
    else:
        return 'D'
    
def Attendence_marks(norm):
    if norm >= 0.9:
        return 10
    elif norm >= 0.75:
        return 9
    elif norm >= 0.6:
        return 7
    elif norm >= 0.4:
        return 5
    else:
        return 3

df['Attendences'] = df['Normalized'].apply(Attendence_marks)

# # converting to csv
# df.to_csv('Students_data.csv',index=False)

# plotting
# plt.figure(figsize=(10,6))
bars = plt.bar(df['Name'],df['Normalized'])

# Annotate bars with grade
for bar,grade in zip(bars,df['Grade']):
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.02,
        grade,
        ha='center'
    )

# Plot using seaborn
sns.barplot(x='Name', y='Score', data=df)

# Structuring the plot
plt.title('Normalized Scores of Students')
plt.xlabel('Students')
plt.ylabel('Normalized Scores')
# plt.ylim(0,1.1)
# plt.grid(True,axis='y',linestyle='--',alpha= 0.6)
plt.tight_layout()


plt.show()