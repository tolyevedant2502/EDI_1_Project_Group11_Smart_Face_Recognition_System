"""Repeatable tests; mocks are used only in tests, never in production."""
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import database
import pipeline
from face_recognition import decide
from registeration import register_participant
from explanable_ai import QualityReport

class SystemTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.old_path=database.DATABASE_PATH
        database.DATABASE_PATH=Path(self.directory.name)/"test.db"
        database.init_db()
        self.v=np.zeros(512,dtype=np.float32);self.v[0]=1
        self.w=np.zeros(512,dtype=np.float32);self.w[1]=1
    def tearDown(self):
        database.DATABASE_PATH=self.old_path
        self.directory.cleanup()

    def test_match_thresholds_and_empty(self):
        self.assertEqual(decide(self.v,{}).decision,"NO MATCH")
        self.assertEqual(decide(self.v,{"one":[self.v]}).decision,"MATCH")
        self.assertEqual(decide(self.w,{"one":[self.v]}).decision,"NO MATCH")
        self.assertEqual(decide(self.v,{"one":[self.v],"two":[self.v]}).decision,"UNCERTAIN")
        self.assertEqual(decide(self.v,{"one":[0.4*self.v+0.9165*self.w]}).decision,"UNCERTAIN")

    def test_registration_and_deletion(self):
        self.assertRaises(ValueError,database.add_profile,"Student",self.v,False)
        self.assertRaises(ValueError,register_participant,"Student",{"status":"SPOOF DETECTED"},True)
        pid=register_participant("Test participant",{"status":"READY","embedding":self.v},True)
        self.assertEqual(database.get_profile(pid)["name"],"Test participant")
        self.assertRaises(ValueError,database.add_profile,"Duplicate",self.v,True)
        database.add_history("MATCHED",pid,1,"Good","REAL FACE",0.4)
        self.assertEqual(database.history()[0]["participant_id"],pid)
        self.assertTrue(database.delete_profile(pid))
        self.assertFalse(database.load_embeddings())
        self.assertFalse(database.history())

    def test_quality_gate_stops_spoof(self):
        frame=np.zeros((120,120,3),np.uint8)
        with patch("pipeline.detector",return_value=(None,None)),patch("pipeline.detect_faces",return_value=[(10,10,90,90)]),patch("pipeline.assess",return_value=QualityReport(False,["Dark"],{})),patch("pipeline.evaluate") as spoof:
            result=pipeline.analyze(frame)
            self.assertEqual(result["status"],"RECAPTURE")
            spoof.assert_not_called()

    def test_spoof_gate_stops_recognition(self):
        frame=np.zeros((120,120,3),np.uint8)
        with patch("pipeline.detector",return_value=(None,None)),patch("pipeline.detect_faces",return_value=[(10,10,90,90)]),patch("pipeline.assess",return_value=QualityReport(True,[],{})),patch("pipeline.evaluate",return_value=(False,.98)),patch("pipeline.get_faces") as arc:
            result=pipeline.analyze(frame)
            self.assertEqual(result["status"],"SPOOF DETECTED")
            arc.assert_not_called()

    def test_recognition_and_automatic_storage(self):
        frame=np.zeros((120,120,3),np.uint8)
        pid=database.add_profile("Synthetic profile",self.v,True)
        face=SimpleNamespace(bbox=(10,10,100,100),normed_embedding=self.v,det_score=.95)
        with patch("pipeline.detector",return_value=(None,None)),patch("pipeline.detect_faces",return_value=[(10,10,90,90)]),patch("pipeline.assess",return_value=QualityReport(True,[],{})),patch("pipeline.evaluate",return_value=(True,.90)),patch("pipeline.get_faces",return_value=[face]):
            result=pipeline.analyze(frame)
            self.assertEqual(result["status"],"MATCHED")
            self.assertEqual(result["profile"]["participant_id"],pid)
            pipeline.log_attempt(result)
            self.assertEqual(database.history()[0]["result"],"MATCHED")

    def test_real_detector_on_blank(self):
        result=pipeline.analyze(np.zeros((240,320,3),np.uint8))
        self.assertEqual(result["status"],"RECAPTURE")
        self.assertEqual(result["face_count"],0)

    def test_bad_image(self):
        self.assertRaises(ValueError,pipeline.decode_image,b"not an image")

if __name__=="__main__":
    unittest.main()
