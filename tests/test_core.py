import os
import pathlib

import pandas as pd
import pytest

from tlo.core import read_pars
from tlo.methods.mockitis import Mockitis


class TestReadParameters:
    """Tests for reading parameters from a resource file (`read_pars()`, which replaces `load_parameters_from_dataframe`)

    Parameters no longer have declared types: each value is read as what it is written as.
    """
    def setup_method(self):
        test_resource = pathlib.Path(os.path.dirname(__file__)) / "resources/ResourceFile_load-parameters.xlsx"

        self.resource = pd.read_excel(test_resource, sheet_name="parameter_values")

    def test_happy_path(self):
        """Simple case parsing from excel file dataframe"""

        parameters = read_pars(self.resource)

        assert isinstance(parameters['int_basic'], int)
        assert isinstance(parameters['real_basic'], float)
        assert isinstance(parameters['categorical_basic'], str)
        assert isinstance(parameters['list_basic_int'], list)
        assert isinstance(parameters['list_basic_real'], list)
        assert isinstance(parameters['string_basic'], str)
        assert isinstance(parameters['bool_true'], bool)
        assert isinstance(parameters['bool_false'], bool)
        assert parameters['list_basic_int'] == [1, 2, 3, 4]
        assert parameters['list_basic_real'] == [0.1, 0.2, 0.4, 0.5]
        assert parameters['bool_true'] is True
        assert parameters['bool_false'] is False
        assert pd.Timestamp(parameters['date']) == pd.Timestamp("2015-02-01")

    def test_string_stripping(self):
        """Strings should have left and right whitespace trimmed"""
        resource = self.resource.copy()
        resource.loc[resource.parameter_name == 'string_basic', 'value'] = ' string_with_space    '
        parameters = read_pars(resource)

        assert parameters['string_basic'] == 'string_with_space'

    @pytest.mark.parametrize("list_value", ["[1, 2, 3", "[1 2, 3]", "['a' 'b', 'c']"])
    def test_invalid_list(self, list_value):
        """List input isn't parsable as a list

        should raise an Exception"""
        resource = self.resource.copy()
        resource.loc[resource.parameter_name == 'list_basic_int', 'value'] = list_value
        with pytest.raises(ValueError):
            read_pars(resource)

    def test_bools(self):
        parameters = read_pars(self.resource)
        assert parameters['bool_true'] is True
        assert parameters['bool_false'] is False

    @pytest.mark.parametrize("value", ["False", "FALSE", "false"])
    def test_read_bool_from_text(self, value):
        """ False written as text is read as False """
        resource = self.resource.copy()
        resource.loc[resource.parameter_name == 'bool_false', 'value'] = value
        assert read_pars(resource)['bool_false'] is False


def test_parameter_not_in_module_raises():
    """ Setting a parameter that a module does not have raises an error (as a parameter in a resource file that the
    module did not declare did) """
    module = Mockitis()
    with pytest.raises(KeyError):
        module.parameters['new_value'] = 1
