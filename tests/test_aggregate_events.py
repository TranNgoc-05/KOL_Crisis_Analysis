import unittest
import tempfile
from pathlib import Path
import pandas as pd
from src.features.aggregate_events import aggregate,load,tests,DAY
from src.explanation.extract_keywords import extract

class EventTests(unittest.TestCase):
    def setUp(self):
        self.d = pd.DataFrame(dict(sample_uid=['1','2','3'],event_id=['a','a','b'],
            KOL_name=['A','A','B'],event_type=['Drama','Drama','Positive'],cmt_days_from_T=[0,0,14],
            commenter_id=['1','1','2'],post_id=['p','p','q'],reply_count=[2,1,0],
            metadata_review=[False]*3,human=[1]*3,llm=[0]*3,model=[0]*3,
            negative=[1,0,0],positive=[0,0,1],neutral=[0,1,0],
            label=['negative','neutral','positive'],model_score=[float('nan')]*3))
    def test_counts(self):
        a=aggregate(self.d).iloc[0]
        self.assertEqual((a.ari,a.total_replies,a.unique_commenters),(50,3,1))
    def test_days(self):
        x=aggregate(self.d,True)
        self.assertEqual((len(x),x.ari.isna().sum(),x.total_comments.sum()),(30,28,3))
        self.assertEqual(x.iloc[-1].ari,0)
    def test_direction(self):
        s,_=tests(self.d,.5)
        self.assertEqual(s.iloc[0].rank_biserial,1)
    def test_text_join(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'text.csv'
            x=pd.DataFrame(dict(sample_uid=['3','2','1'],text_phobert=['tốt','ổn','tệ']))
            x.to_csv(path,index=False)
            r=extract(self.d,path,1,5)
            self.assertEqual(r.query("subset=='negative'").term.tolist(),['tệ'])
            x.iloc[:-1].to_csv(path,index=False)
            with self.assertRaises(ValueError):
                extract(self.d,path,1,5)
    @unittest.skipUnless(Path('data/features/comments_t0_t14_sentiment.csv').exists(),'Need real data')
    def test_project(self):
        d=load('data/features/comments_t0_t14_sentiment.csv')
        self.assertEqual(len(aggregate(d,True)),435)
        self.assertEqual(tests(d,.5)[0].iloc[0].U_drama,208)
    def test_stopwords(self):
        from src.explanation.extract_keywords import phrases
        terms=list(phrases('là mà có thì không tốt. nhân viên'))
        self.assertIn('không tốt',terms)
        self.assertIn('nhân viên',terms)
        self.assertNotIn('tốt nhân',terms)
        self.assertNotIn('thì',terms)
    def test_redundancy(self):
        from src.explanation.extract_keywords import redundant
        self.assertTrue(redundant('viên',['nhân viên']))
        self.assertFalse(redundant('viên',['viênmãn']))
    def test_empty_negative(self):
        from src.explanation.extract_keywords import topics
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'text.csv'
            pd.DataFrame({'sample_uid':['1','2','3'],'comment_text_clean':['tệ','ổn','tốt']}).to_csv(path,index=False)
            t=topics(aggregate(self.d),extract(self.d,path,1,5))
            self.assertEqual(len(t),4)
            self.assertEqual(t.iloc[-1].status,'no_comments')
