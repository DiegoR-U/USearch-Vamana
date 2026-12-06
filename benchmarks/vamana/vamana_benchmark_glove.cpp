#include <iostream>
#include <vector>
#include <chrono>
#include <utility>
#include <thread>
#include <string>
#include <usearch/index_dense.hpp>
#include <usearch/index_plugins.hpp>
#include "../herramientas/lector.hpp"

using namespace std;
using namespace unum::usearch;

int main(int argc, char *argv[]) {
	
	//Recuperamos los vectores del .bin
	vector<vector<float>> vectores = cargarArchivo<float>("datasets/bin/glove200_train.bin");
	vector<vector<float>> consultas = cargarArchivo<float>("datasets/bin/glove200_test.bin");
	vector<vector<uint32_t>> exactos = cargarArchivo<uint32_t>("datasets/bin/glove200_neighbors.bin");
	
	//Creamos el indice
	metric_punned_t metrica = metric_punned_t::builtin(200, metric_kind_t::cos_k, scalar_kind_t::f32_k);
	index_config_vamana_t config(96);
	auto resultado = index_dense_t::make_vamana(metrica, config);
	
	if (!resultado)
	{
		cout << resultado.error.what() << endl;
		return 1;
	}
	
	index_dense_t index = std::move(resultado.index);
	
	
	//Calculamos el tiempo de construccion
	auto init_construction = chrono::steady_clock::now();
	
	error_t error_construction = index.vamana_build(vectores);
	
	auto end_construction = chrono::steady_clock::now();
	
	if (error_construction)
	{
		cout << error_construction.what() << endl;
		return 1;
	}
	
	double tiempo_construction = chrono::duration<double>(end_construction - init_construction).count();
	
	
	//Calculamos el tiempo de kmeans
	auto init_kmeans = chrono::steady_clock::now();
	
	error_t error_kmeans = index.kmeans(16, 8);
	
	auto end_kmeans = chrono::steady_clock::now();
	
	if (error_kmeans)
	{
		cout << error_kmeans.what() << endl;
		return 1;
	}
	
	double tiempo_kmeans = chrono::duration<double>(end_kmeans - init_kmeans).count();
	
	
	//Calculamos el tiempo de consultas
	size_t L_search = 192;
	size_t wanted = 75;
	size_t querys = 1000;
	
	vector<vector<uint32_t>> vecinos(querys);
	vector<double> tiempo(6, 0);	
	
	double tiempo_search = 0;
	
	vector<thread> hilos;
	vector<string> errores(6);
	
	vector<size_t> distancias = {0, querys/6, querys/3, querys/2, (2 * querys)/3, (5 * querys)/6, querys};
	
	for (size_t i = 0; i < 6; i++)
	{
		hilos.emplace_back([&, i]()
		{
			size_t init = distancias[i];
			size_t fin = distancias[i+1];
			
			for (size_t j = init; j < fin; j++)
			{
				auto init_search = chrono::steady_clock::now();
				
				auto vamana_busqueda = index.search_vamana(consultas[j].data(), L_search, wanted, i);
				
				auto end_search = chrono::steady_clock::now();
				
				tiempo[i] += chrono::duration<double>(end_search - init_search).count();
				
				if (!vamana_busqueda)
				{
					errores[i] = vamana_busqueda.error.what();
					break;
				}
				
				for (size_t k = 0; k < vamana_busqueda.size(); k++)
					vecinos[j].push_back(vamana_busqueda[k].member.key);
			}
		});
	}
	
	for (thread& hilo : hilos)
		hilo.join();
	
	for (size_t i = 0; i < 6; i++)
	{
		if (!errores[i].empty())
		{
			cout << errores[i] << endl;
			return 1;
		}
	}
	
	for (double time : tiempo)
		tiempo_search += time;
	
	double latencia_microseg = tiempo_search * 1000000.0 / querys;
	
	
	//Calculamos el recall
	size_t aciertos = 0;
	
	for (size_t i = 0; i < querys; i++)
	{
		for (uint32_t id : vecinos[i])
		{
			for (size_t j = 0; j < wanted; j++)
			{
				if (exactos[i][j] == id)
				{
					aciertos++;
					break;
				}
			}
		}
	}
	
	double recall = double(aciertos) / (querys * wanted);
	
	
	//Calcular tiempo y recall con abs
	double gamma = 0.05;
	
	vector<vector<uint32_t>> vecinos_abs(querys);
	vector<double> tiempo_abs(6, 0);	
	
	double tiempo_search_abs = 0;
	
	vector<thread> hilos_abs;
	vector<string> errores_abs(6);
	
	for (size_t i = 0; i < 6; i++)
	{
		hilos_abs.emplace_back([&, i]()
		{
			size_t init = distancias[i];
			size_t fin = distancias[i+1];
			
			for (size_t j = init; j < fin; j++)
			{
				auto init_search_abs = chrono::steady_clock::now();
				
				auto vamana_busqueda_abs = index.adaptive_beam_search(consultas[j].data(), wanted, gamma, i);
				
				auto end_search_abs = chrono::steady_clock::now();
				
				tiempo_abs[i] += chrono::duration<double>(end_search_abs - init_search_abs).count();
				
				if (!vamana_busqueda_abs)
				{
					errores_abs[i] = vamana_busqueda_abs.error.what();
					break;
				}
				
				for (size_t k = 0; k < vamana_busqueda_abs.size(); k++)
					vecinos_abs[j].push_back(vamana_busqueda_abs[k].member.key);
			}
		});
	}
	
	for (thread& hilo : hilos_abs)
		hilo.join();
	
	for (size_t i = 0; i < 6; i++)
	{
		if (!errores_abs[i].empty())
		{
			cout << errores_abs[i] << endl;
			return 1;
		}
	}
	
	for (double time : tiempo_abs)
		tiempo_search_abs += time;
	
	double latencia_microseg_abs = tiempo_search_abs * 1000000.0 / querys;
	
	
	//Calculamos el recall
	size_t aciertos_abs = 0;
	
	for (size_t i = 0; i < querys; i++)
	{
		for (uint32_t id : vecinos_abs[i])
		{
			for (size_t j = 0; j < wanted; j++)
			{
				if (exactos[i][j] == id)
				{
					aciertos_abs++;
					break;
				}
			}
		}
	}
	
	double recall_abs = double(aciertos_abs) / (querys * wanted);
	
	cout << "Nodos: " << index.size() << endl;
	cout << "T. Construccion: " << tiempo_construction << " segundos" << endl;
	cout << "T. KMeans: " << tiempo_kmeans << " segundos" << endl;
	
	cout << "RESULTADOS GREEDYSEARCH" << "\n\n";
 	cout << "T. Promedio - Consulta " << latencia_microseg << " microsegundos" << endl;
	cout << "Recall@" << wanted << ": " << recall << endl;
	cout << "Aciertos: " << aciertos << "/" << querys * wanted << "\n\n";
	
	cout << "RESULTADOS ADAPTIVE BEAM SEARCH" << "\n\n";
	cout << "T. Promedio - Consulta " << latencia_microseg_abs << " microsegundos" << endl;
	cout << "Recall@" << wanted << ": " << recall_abs << endl;
	cout << "Aciertos: " << aciertos_abs << "/" << querys * wanted << "\n\n";
		
	return 0;
}

