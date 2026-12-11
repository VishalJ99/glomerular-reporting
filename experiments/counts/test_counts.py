import unittest
from .run import predict

class CountsTest(unittest.TestCase):
    def test_three_sections_and_strict_threshold(self):
        detections=[]
        for section,n in enumerate((10,7,3)):
            detections.extend({'x':section*200+10+j,'y':10,'score':.90} for j in range(n))
        detections.append({'x':11,'y':11,'score':.899})
        slide={'biopsy':'synthetic','slide_id':'s','stain':'PAS','mpp_x':.25,'mpp_y':.25,'width':1000,'height':1000,
               'boxes':[[i*200,0,i*200+100,100,.20] for i in range(3)],'detections':detections}
        out=predict({'slides':[slide],'reference_counts':{'synthetic':7}})
        self.assertEqual(out['predictions'][0]['pred'],7)
        self.assertTrue(out['predictions'][0]['adequacy_ge7']);self.assertFalse(out['predictions'][0]['adequacy_ge10'])
        self.assertEqual(out['evaluation']['mae'],0)
        self.assertEqual(out['evaluation']['adequacy']['7']['tp'],1)

    def test_two_sections_use_upper_and_empty_section_retained(self):
        slide={'biopsy':'synthetic','slide_id':'s','stain':'Jones','mpp_x':.25,'mpp_y':.25,'width':1000,'height':1000,
               'boxes':[[0,0,100,100,.9],[200,0,300,100,.9]],'detections':[{'x':10,'y':10,'score':.92}]}
        out=predict({'slides':[slide]})
        self.assertEqual(out['predictions'][0]['pred'],1);self.assertEqual(out['predictions'][0]['n_candidates'],2)

if __name__=='__main__':unittest.main()
