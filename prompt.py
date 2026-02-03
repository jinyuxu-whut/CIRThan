prompt = '''
You need to simplify the original description level3 into two simpler descriptions. 
The first simplified description, level2, needs to remove background and surrounding environment information. 
The second simplified description, level1, needs to focus only on the main content of the specific person or image, building upon the first. 
You must ensure that: The text length meets the requirements of level3, level2, and level1; 
The output must follow the JSON format below: 
{{"level3":"","level2":"","level1":""}}, Original description: {}.
'''