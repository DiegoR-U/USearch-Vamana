#pragma once

#include <iostream>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>

using namespace std;

template <typename T>
vector<vector<T>> cargarArchivo(const string& ruta)
{
	ifstream archivo(ruta, ios::binary);
	
	if (!archivo.is_open())
	{
		cout << "No se pudo abrir el archivo" << endl;
		return {};
	}
	
	uint32_t filas;
	archivo.read(reinterpret_cast<char*>(&filas), sizeof(filas));
	
	uint32_t columnas;
	archivo.read(reinterpret_cast<char*>(&columnas), sizeof(columnas));
	
	vector<vector<T>> vectores(filas, vector<T>(columnas));
	
	for (uint32_t i = 0; i < filas; i++)
		archivo.read(reinterpret_cast<char*>(vectores[i].data()), sizeof(T) * columnas);
	
	return vectores;
}
